"""
Benchmarks. Every number quoted in the README comes from this file.

  python evals/run.py figures        table reader vs hand-read figures           (seconds, offline)
  python evals/run.py calculations   growth and margin questions                 (~2 min, offline)
  python evals/run.py retrieval      hit rate and MRR for four search methods    (~3 min, offline)
  python evals/run.py answers        full questions through a running server     (uses Groq quota)

Add --root PATH to 'calculations' to score another checkout, such as an older commit.
Results are written to evals/results/.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "evals" / "results"
GOLD = json.loads((ROOT / "evals" / "golden.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(ROOT / "api"))


def save(name, result):
    OUT.mkdir(exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (OUT / f"{name}.json").write_text(json.dumps({"commit": commit, **result}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


def numbers_in(obj):
    from ipo_core.verify import _flatten
    return _flatten(obj)


def figures(_):
    from ipo_core.facts import load_facts
    rows = []
    for ipo, concepts in GOLD["figures"].items():
        facts = load_facts(ROOT / "data" / "processed", ipo)
        for c, years in concepts.items():
            for y, want in years.items():
                if y != "page":
                    got = facts.get(c, {}).get(y, {}).get("value")
                    rows.append({"ipo": ipo, "metric": c, "year": y, "want": want, "got": got,
                                 "result": "correct" if got == want else "not found" if got is None else "wrong"})
    count = lambda r: sum(x["result"] == r for x in rows)
    save("figures", {"summary": {"total": len(rows), "correct": count("correct"), "not_found": count("not found"), "wrong": count("wrong")}, "rows": rows})


def expected_rate(case):
    f = GOLD["figures"][case["ipo"]]
    if "growth" in case:
        c, a, b = case["growth"]
        return (f[c][b] - f[c][a]) / abs(f[c][a]) * 100
    c, y = case["margin"]
    return f[c][y] / f["revenue"][y] * 100


def calculations(args):
    """The language model is mocked: this scores only what the code computes before writing starts."""
    root = Path(args.root).resolve() if args.root else ROOT
    os.chdir(root)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    for sub in ("src/agents", "src/generation", "src/retrieval", "src/tools", "src/utils"):
        sys.path.insert(0, str(root / sub))
    from financial_agent import run_financial_agent
    from llm_generator import get_chat_llm
    rows = []
    for case in GOLD["calculations"]:
        r = run_financial_agent(case["q"], top_k=5, ipo_id=case["ipo"], llm=get_chat_llm(provider="mock"))
        verified = r.get("verified_calculations") or {}
        computed = [r["calculation"], verified.get("items")]
        said_missing = bool(r["extraction_result"].get("missing_data") or verified.get("missing"))
        if case.get("missing"):
            ok = said_missing and not verified.get("items")
            result = "correct" if ok else "wrong"
        else:
            want = expected_rate(case)
            hit = any(abs(n - abs(want)) < 0.011 for n in numbers_in([c for c in computed if c]))
            result = "correct" if hit else "not computed"
        rows.append({**case, "result": result, "summary": (r["calculation"] or {}).get("summary")})
        print(f"{result:13} {case['ipo']:18} {case['q']}")
    count = lambda x: sum(r["result"] == x for r in rows)
    save(args.name or "calculations", {"summary": {"total": len(rows), "correct": count("correct"), "not_computed": count("not computed"), "wrong": count("wrong")}, "rows": rows})


def retrieval(_):
    os.chdir(ROOT)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    for sub in ("src/retrieval", "src/utils"):
        sys.path.insert(0, str(ROOT / sub))
    import hybrid_retriever as h
    from bm25_retriever import bm25_search
    pages = {d["id"]: d["metadata"]["page"] for d in h.documents}
    flt = {"ipo_id": "moel_ipo", "is_latest": True}
    data = json.loads((ROOT / "data" / "corrected_evaluation_dataset.json").read_text(encoding="utf-8"))
    ranks = {m: [] for m in ("keyword", "semantic", "hybrid", "hybrid + reranker")}
    for case in data:
        q, want = case["query"], {pages[i] for i in case["expected_ids"]}
        dense = h.vector_store.similarity_search_with_score(q, k=20, filter={"$and": [{k: v} for k, v in flt.items()]})
        sparse = bm25_search(q, h.bm25, h.documents, 20, flt)
        found = {
            "keyword": [r["document"]["metadata"]["page"] for r in sparse[:10]],
            "semantic": [d.metadata["page"] for d, _ in dense[:10]],
            "hybrid": [pages[r["document_id"]] for r in h.reciprocal_rank_fusion(dense, sparse, top_k=10)],
            "hybrid + reranker": [pages[r["document_id"]] for r in h.hybrid_search(q, top_k=10, use_reranker=True, ipo_id="moel_ipo")],
        }
        for m, ps in found.items():
            ranks[m].append(next((i for i, p in enumerate(ps, 1) if p in want), None))
    n = len(data)
    summary = {m: {"queries": n, "page_hit@5": sum(bool(r and r <= 5) for r in rs), "page_hit@10": sum(bool(r) for r in rs),
                   "mrr@10": round(sum(1 / r for r in rs if r) / n, 3)} for m, rs in ranks.items()}
    save("retrieval", {"summary": summary, "ranks": {m: dict(zip([c["id"] for c in data], rs)) for m, rs in ranks.items()}})


REFUSAL = ("insufficient evidence", "not disclosed", "not reported", "no data", "does not", "not contain", "cannot be", "could not",
           "not available", "not provide", "no information", "no revenue", "not found", "no mention", "not include", "unable")


def answers(args):
    rows = []
    for case in GOLD["answers"]:
        body = json.dumps({"query": case["q"], "ipo_id": case["ipo"], "document_target": "latest"}).encode()
        start = time.time()
        with urllib.request.urlopen(urllib.request.Request(args.url + "/api/research", body, {"Content-Type": "application/json"}), timeout=180) as r:
            d = json.load(r)
        text = d["answer"]
        plain = text.replace(",", "").lower()
        if d.get("error"):
            result = "error"
        elif case.get("refuse"):
            result = "correct" if any(p in text.lower().replace("\u202f", " ") for p in REFUSAL) else "wrong"
        else:
            result = "correct" if all(e.replace(",", "").lower() in plain for e in case["expect"]) else "wrong"
        v = d.get("verification") or {}
        rows.append({**case, "result": result, "seconds": round(time.time() - start, 1), "check": v, "answer": text})
        print(f"{result:8} {rows[-1]['seconds']:5}s {v.get('status', '-'):13} {case['q']}", flush=True)
        time.sleep(args.pause)
    ok = [r for r in rows if r["result"] != "error"]
    total = lambda k: sum(r["check"].get(k, 0) for r in ok)
    should_refuse = [r for r in ok if r.get("refuse")]
    should_answer = [r for r in ok if not r.get("refuse")]
    save(args.name or "answers", {"summary": {
        "questions": len(rows), "errors": len(rows) - len(ok),
        "answerable_correct": f"{sum(r['result'] == 'correct' for r in should_answer)}/{len(should_answer)}",
        "refusals_correct": f"{sum(r['result'] == 'correct' for r in should_refuse)}/{len(should_refuse)}",
        "figures_confirmed": f"{total('numbers_verified')}/{total('numbers_total')}",
        "citations_confirmed": f"{total('citations_valid')}/{total('citations_total')}",
        "median_seconds": statistics.median(r["seconds"] for r in ok) if ok else None}, "rows": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["figures", "calculations", "retrieval", "answers"])
    ap.add_argument("--root")
    ap.add_argument("--name")
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--pause", type=float, default=4, help="seconds between questions, for free-tier rate limits")
    a = ap.parse_args()
    globals()[a.what](a)
