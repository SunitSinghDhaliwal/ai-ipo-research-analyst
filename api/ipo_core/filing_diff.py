"""
Compares a company's draft (DRHP) and final (RHP) prospectus. No LLM involved.

Answers the question an analyst has on RHP day: what is different from the
draft I already read? Covers risk factors (added, dropped, re-ranked) and
headline figures (new years, restated years).
"""
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from .figures import CONCEPT_NAMES, annual_figures, filing_unit, is_full_year

MATCH_THRESHOLD = 0.45    # below this, two risk factors are treated as different
SPLIT_THRESHOLD = 0.45    # a leftover risk this close to an already paired one was split from it, or merged into it
RANK_MOVE = 10            # positions moved before a re-ranking is worth reporting
_STOP = set("the a an of to in and or our we us may be by for on as at is are that which with from could any not have has "
            "such this these will would if their its it was were been other under than also fiscal fiscals march september "
            "respectively company million ended period months six year".split())


def extract_risk_factors(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Numbered risk factors with heading, page and body. Numbers must run 1, 2, 3... so stray lists are ignored."""
    start = next((i for i, p in enumerate(pages)
                  if re.search(r"SECTION\s+II\s*[:–—-]\s*RISK FACTORS", p["text"]) and p["page"] > 10), None)
    if start is None:
        return []
    end = next((i for i in range(start + 1, len(pages))
                if re.search(r"SECTION\s+III\s*[:–—-]", pages[i]["text"])), len(pages))
    lines = [(p["page"], ln.strip()) for p in pages[start:end] for ln in p["text"].split("\n") if ln.strip()]

    marks, expected = [], 1
    for i, (_, ln) in enumerate(lines):
        m = re.match(rf"{expected}\.(?:\s+(.*))?$", ln)
        following = (m.group(1) or (lines[i + 1][1] if i + 1 < len(lines) else "")) if m else ""
        if m and re.match(r"[A-Z“\"₹]|\d[\d,.]*(?:%,? |%? (?=[a-z]))", following) and len(following) > 25:
            marks.append(i)
            expected += 1

    risks = []
    for n, i in enumerate(marks):
        stop = marks[n + 1] if n + 1 < len(marks) else min(i + 80, len(lines))
        block = lines[i:stop]
        first = re.sub(r"^\d+\.\s*", "", block[0][1])
        body = ([first] if first else []) + [ln for _, ln in block[1:] if not re.fullmatch(r"\d{1,3}", ln)]
        heading: List[str] = []
        for ln in body[:9]:
            heading.append(ln)
            if ln.endswith((".", ".”")) and len(ln) < 105:
                break
        risks.append({"number": n + 1, "page": block[0][0], "heading": re.sub(r"\s+", " ", " ".join(heading)).strip(),
                      "text": " ".join(body)})
    return risks


def _tokens(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _STOP]


def _vectors(docs: List[List[str]]) -> List[Dict[str, float]]:
    df = Counter(w for d in docs for w in set(d))
    out = []
    for d in docs:
        v = {w: (1 + math.log(c)) * math.log(1 + len(docs) / df[w]) for w, c in Counter(d).items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out.append({w: x / norm for w, x in v.items()})
    return out


def _cos(a: Dict[str, float], b: Dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def diff_risk_factors(old: List[Dict[str, Any]], new: List[Dict[str, Any]]) -> Dict[str, Any]:
    both = old + new
    heads = _vectors([_tokens(r["heading"]) for r in both])
    bodies = _vectors([_tokens(r["text"]) for r in both])
    n = len(old)
    pairs = []
    for i in range(n):
        for j in range(len(new)):
            score = max(_cos(heads[i], heads[n + j]), _cos(bodies[i], bodies[n + j]))
            pairs.append((score, i, j))
    pairs.sort(reverse=True)
    best_old = {}
    best_new = {}
    for s, i, j in pairs:
        best_old.setdefault(i, (s, j))
        best_new.setdefault(j, (s, i))
    matched_old, matched_new, moved = set(), set(), []
    for s, i, j in pairs:
        if s < MATCH_THRESHOLD:
            break
        if i in matched_old or j in matched_new:
            continue
        matched_old.add(i)
        matched_new.add(j)
        if abs(old[i]["number"] - new[j]["number"]) >= RANK_MOVE:
            moved.append({"heading": new[j]["heading"], "from": old[i]["number"], "to": new[j]["number"],
                          "drhp_page": old[i]["page"], "rhp_page": new[j]["page"]})

    def describe(r, best, other):
        s, k = best
        return {"number": r["number"], "page": r["page"], "heading": r["heading"], "related": s >= SPLIT_THRESHOLD,
                "closest": {"number": other[k]["number"], "page": other[k]["page"], "similarity": round(s, 2)}}

    return {
        "drhp_count": len(old), "rhp_count": len(new), "matched": len(matched_old),
        "added": [describe(r, best_new[j], old) for j, r in enumerate(new) if j not in matched_new],
        "dropped": [describe(r, best_old[i], new) for i, r in enumerate(old) if i not in matched_old],
        "moved": sorted(moved, key=lambda m: m["to"]),
    }


def diff_figures(old: Dict[str, Any], new: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for concept, name in CONCEPT_NAMES.items():
        o = {p: f for p, f in old.get(concept, {}).items() if is_full_year(p)}
        n = {p: f for p, f in new.get(concept, {}).items() if is_full_year(p)}
        if not o or not n:
            continue
        for period in sorted(set(o) | set(n)):
            a, b = o.get(period), n.get(period)
            if b and not a and period > max(o):
                prior = n.get(f"FY{int(period[2:]) - 1}")
                growth = None
                if prior and prior["value"] and prior["unit"] == b["unit"]:
                    growth = round((b["value"] - prior["value"]) / abs(prior["value"]) * 100, 2)
                out.append({"metric": name, "period": period, "kind": "new_year", "drhp": None, "rhp": b,
                            "yoy_pct": growth, "prior": prior, "prior_period": f"FY{int(period[2:]) - 1}"})
            elif a and b and a["unit"] == b["unit"]:
                same = abs(a["value"] - b["value"]) < 0.051
                out.append({"metric": name, "period": period, "kind": "unchanged" if same else "changed",
                            "drhp": a, "rhp": b, "yoy_pct": None})
    return out


def load_filing(directory: Path) -> Dict[str, Any]:
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))
    return {"pages": read("pages.json"), "tables": read("tables.json")}


def _cite_risks(risks: List[Dict[str, Any]], directory: Path) -> None:
    """Attach the passage each risk starts in. Given only a page, the model makes up a source ID."""
    plain = lambda s: re.sub(r"\W+", "", s).lower()
    by_page: Dict[int, List[Dict[str, Any]]] = {}
    for c in json.loads((directory / "text_chunks.json").read_text(encoding="utf-8")):
        by_page.setdefault(c["page"], []).append(c)
    for r in risks:
        on_page, start = by_page.get(r["page"], []), plain(r["heading"])[:40]
        hit = next((c for c in on_page if start in plain(c["text"])), on_page[0] if on_page else None)
        r["source_id"] = hit["chunk_id"] if hit else None


def compare_filings(drhp_dir: Path, rhp_dir: Path) -> Dict[str, Any]:
    old, new = load_filing(drhp_dir), load_filing(rhp_dir)
    unit_old = filing_unit([p["text"] for p in old["pages"]])
    unit_new = filing_unit([p["text"] for p in new["pages"]])
    risks = diff_risk_factors(extract_risk_factors(old["pages"]), extract_risk_factors(new["pages"]))
    _cite_risks(risks["added"], rhp_dir)
    meta = lambda f: {"filing_date": f["pages"][0].get("filing_date"), "pages": len(f["pages"])}
    return {
        "company": new["pages"][0].get("company"), "ipo_id": new["pages"][0].get("ipo_id"),
        "drhp": meta(old), "rhp": meta(new),
        "risk_factors": risks,
        "figures": diff_figures(annual_figures(old["tables"], unit_old), annual_figures(new["tables"], unit_new)),
        "method": "Computed by rules from both filings, with no AI model. Risk factors are paired by wording similarity, "
                  "so a heavily rewritten risk can show up as both added and dropped. Items marked as related share wording with an "
                  "existing risk and were probably split out of it or merged into it.",
    }


def find_filings(processed_dir: Optional[Path], ipo_id: str) -> Dict[str, Path]:
    """{'DRHP': dir, 'RHP': dir} for one company."""
    found: Dict[str, Path] = {}
    for d in sorted(processed_dir.iterdir()) if processed_dir and processed_dir.exists() else []:
        chunks = d / "text_chunks.json"
        if not chunks.exists():
            continue
        with open(chunks, encoding="utf-8") as f:
            head = f.read(20000)
        ipo = re.search(r'"ipo_id":\s*"([^"]+)"', head)
        doc = re.search(r'"document_type":\s*"([^"]+)"', head)
        if ipo and doc and ipo.group(1) == ipo_id:
            found[doc.group(1).upper()] = d
    return found


def cached_comparison(processed_dir: Optional[Path], ipo_id: str) -> Optional[Dict[str, Any]]:
    """Comparison for a company with both filings, or None. Recomputed when either filing changes."""
    f = find_filings(processed_dir, ipo_id)
    if "DRHP" not in f or "RHP" not in f:
        return None
    return _compare(str(f["DRHP"]), str(f["RHP"]), tuple((d / "tables.json").stat().st_mtime for d in (f["DRHP"], f["RHP"])))


@lru_cache(maxsize=8)
def _compare(drhp: str, rhp: str, _mtimes: tuple) -> Dict[str, Any]:
    return compare_filings(Path(drhp), Path(rhp))


def comparison_prompt(processed_dir: Optional[Path], ipo_id: str) -> str:
    c = cached_comparison(processed_dir, ipo_id)
    if not c:
        return ""
    r = c["risk_factors"]
    out = ["RULE-BASED DRHP vs RHP COMPARISON (computed in Python; treat as fact and copy figures exactly):"]
    fresh = [f for f in c["figures"] if f["kind"] == "new_year" and f["yoy_pct"] is not None]
    same = [f for f in c["figures"] if f["kind"] == "unchanged"]
    changed = [f for f in c["figures"] if f["kind"] == "changed"]
    if same:
        years = ", ".join(sorted({f["period"] for f in same}))
        out.append(f"- Years reported in both filings ({years}): {len(same)} headline figures identical, {len(changed)} restated")
    for f in changed:
        out.append(f"- Restated: {f['metric']} {f['period']}: DRHP {f['drhp']['value']:,}, RHP {f['rhp']['value']:,} {f['rhp']['unit']}")
    if fresh:
        year, before = fresh[0]["period"], fresh[0]["prior_period"]
        out.append(f"- {year} is new: the DRHP did not report full-year {year}. The percentages below are growth from {before} to {year}, "
                   f"both taken from the RHP. They are NOT differences between the DRHP and the RHP, so label columns "
                   f"'{before}' and '{year}', never 'DRHP' and 'RHP'. {year} figures are reported results, not projections or forecasts.")
    for f in fresh:
        b, p = f["rhp"], f["prior"]
        out.append(f"  - {f['metric']}: {f['prior_period']} {p['value']:,}, {f['period']} {b['value']:,} {b['unit']} ({f['yoy_pct']:+}%) [{b['source_id']}, Page {b['page']}]")
    out.append(f"- Risk factors: {r['drhp_count']} in DRHP, {r['rhp_count']} in RHP")
    for a in r["added"]:
        how = f"split out of DRHP risk {a['closest']['number']}" if a["related"] else "new"
        cite = f" [{a['source_id']}, Page {a['page']}]" if a.get("source_id") else ""
        out.append(f"- RHP risk {a['number']} ({how}): {a['heading'][:220]}{cite}")
    return "\n".join(out) + "\n"


def comparison_calculation(c: Dict[str, Any]) -> Dict[str, Any]:
    """The comparison's growth figures in the same shape as facts.compute, for display and verification."""
    from .facts import change_item
    items = []
    for f in c["figures"]:
        if f["kind"] == "new_year" and f["prior"]:
            item = change_item(f["metric"], f["prior_period"], f["prior"], f["period"], f["rhp"])
            if item:
                items.append(item)
    return {"method": "deterministic_python", "items": items, "missing": [], "available": []}
