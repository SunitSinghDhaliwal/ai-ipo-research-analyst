"""
Headline annual figures per filing, and the arithmetic done on them.

Both backends answer growth and margin questions from here, so a number on
screen always comes from a cited table cell and a Python formula.
"""
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from .figures import CONCEPT_NAMES, annual_figures, filing_unit, is_full_year
from .filing_diff import cached_comparison, find_filings

_QUERY_TERMS = [
    ("ebitda", r"ebitda"),
    ("pbt", r"(?:profit|loss(?:es)?) before tax|\bpbt\b"),
    ("net_interest_income", r"net interest income|\bnii\b"),
    ("total_income", r"total income"),
    ("revenue", r"revenue|\bsales\b|turnover|top[- ]?line"),
    ("pat", r"profit(?! before)|net loss|loss(?:es)? (?:after|for|in|during|narrow|widen)|loss[- ]making|\bpat\b|net income|earnings|bottom[- ]?line"),
    ("debt", r"debt|borrowings?|leverage"),
    ("net_worth", r"net worth|debt[- ]to[- ]equity"),
    ("total_equity", r"total equity"),
    ("total_assets", r"total assets"),
    ("gross_loans", r"gross loans|loan book"),
]


@lru_cache(maxsize=16)
def _filing_facts(directory: str, _mtime: float) -> Dict[str, Any]:
    d = Path(directory)
    tables = json.loads((d / "tables.json").read_text(encoding="utf-8"))
    pages = d / "pages.json"
    unit = filing_unit([p["text"] for p in json.loads(pages.read_text(encoding="utf-8"))]) if pages.exists() else "₹ million"
    return annual_figures(tables, unit)


def load_facts(processed_dir: Optional[Path], ipo_id: str, scope: str = "latest") -> Dict[str, Any]:
    """{concept: {FYxxxx: figure}}. 'latest' means the RHP when there is one."""
    filings = find_filings(processed_dir, ipo_id)
    doc = {"drhp": "DRHP", "rhp": "RHP"}.get((scope or "").lower(), "RHP" if "RHP" in filings else "DRHP")
    d = filings.get(doc)
    if d is None or not (d / "tables.json").exists():
        return {}
    facts = _filing_facts(str(d), (d / "tables.json").stat().st_mtime)
    return {c: {p: {**f, "document_type": doc} for p, f in per.items() if is_full_year(p)} for c, per in facts.items()}


def reported_values(processed_dir: Optional[Path], ipo_id: str, scope: str = "latest") -> Dict[str, List[float]]:
    """{concept: every value reported, full and part years, in both filings when two are compared}, for the answer checker."""
    out: Dict[str, List[float]] = {}
    for s in ("DRHP", "RHP") if scope == "comparative" else (scope,):
        for concept, periods in load_facts(processed_dir, ipo_id, s).items():
            out.setdefault(concept, []).extend(abs(f["value"]) for f in periods.values())
        for f in part_year_figures(processed_dir, ipo_id, s):
            concept = next(c for c, name in CONCEPT_NAMES.items() if name == f["metric"])
            out.setdefault(concept, []).append(abs(f["value"]))
    return out


def part_year_figures(processed_dir: Optional[Path], ipo_id: str, scope: str = "latest") -> List[Dict[str, Any]]:
    """Quarter and half-year figures, so an answer that presents one as a full year can be caught."""
    filings = find_filings(processed_dir, ipo_id)
    doc = {"drhp": "DRHP", "rhp": "RHP"}.get((scope or "").lower(), "RHP" if "RHP" in filings else "DRHP")
    d = filings.get(doc)
    if d is None or not (d / "tables.json").exists():
        return []
    facts = _filing_facts(str(d), (d / "tables.json").stat().st_mtime)
    return [{"metric": CONCEPT_NAMES[c], "period": p, "value": f["value"]} for c, per in facts.items() for p, f in per.items() if not is_full_year(p)]


def years_in_query(query: str) -> List[str]:
    found = re.findall(r"\b20\d{2}\b|(?:fy|fiscal)\s*'?(\d{2})\b", query, re.I)
    years = {m.group() for m in re.finditer(r"(?<!\d)20\d{2}(?!\d)", query)}
    years |= {f"20{y}" for y in found if y}
    return sorted(f"FY{y}" for y in years)


def concepts_in_query(query: str) -> List[str]:
    q = query.lower()
    return [c for c, pat in _QUERY_TERMS if re.search(pat, q)]


def _cite(f: Dict[str, Any]) -> Dict[str, Any]:
    return {"source_id": f["source_id"], "page": f["page"]}


def change_item(name: str, p0: str, f0: Dict[str, Any], p1: str, f1: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    a, b = f0["value"], f1["value"]
    if f0["unit"] != f1["unit"] or a == 0:
        return None
    pct = (b - a) / abs(a) * 100
    return {"kind": "growth", "metric": name, "from_period": p0, "to_period": p1, "from_value": a, "to_value": b,
            "unit": f1["unit"], "abs_change": round(b - a, 2), "change_pct": round(pct, 2),
            "formula": f"({b:,} − {a:,}) ÷ {abs(a):,} = {pct:+.2f}%", "citations": [_cite(f0), _cite(f1)]}


def compute(query: str, facts: Dict[str, Any], default_concepts: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Calculations a question calls for, plus what it asked for that the filing
    does not report. Returns {"items": [...], "missing": [...], "available": [...]}.
    """
    wanted = concepts_in_query(query) or default_concepts or []
    note = None
    if "net_worth" in wanted and "net_worth" not in facts and "total_equity" in facts:
        note = ("The group's own net worth was not found as a single figure. Give its total equity, call it that, and say so. "
                "A net worth printed beside a subsidiary's name is not the company's.")
    if "net_worth" not in facts:  # the nearest reported figure, shown under its own name
        wanted = ["total_equity" if c == "net_worth" else c for c in wanted]
    concepts = [c for c in dict.fromkeys(wanted) if c in facts]
    asked = years_in_query(query)
    available = sorted({p for c in concepts for p in facts[c]})
    items, missing = [], []
    for c in concepts:
        per, name = facts[c], CONCEPT_NAMES[c]
        missing += [f"{name} for {y}" for y in asked if y not in per]
        if len(asked) == 2:
            pairs = [tuple(asked)]
        elif len(asked) == 1:
            pairs = [(f"FY{int(asked[0][2:]) - 1}", asked[0])]
        else:
            yrs = asked or sorted(per)
            pairs = list(zip(yrs, yrs[1:]))
        for p0, p1 in pairs:
            if p0 in per and p1 in per:
                item = change_item(name, p0, per[p0], p1, per[p1])
                if item:
                    items.append(item)
    if "margin" in query.lower() and "revenue" in facts:
        tops = [c for c in ("ebitda", "pat", "pbt") if c in concepts] or [c for c in ("ebitda", "pat") if c in facts]
        items = []
        for c in tops:
            for p in asked or sorted(facts[c]):
                n, d = facts[c].get(p), facts["revenue"].get(p)
                if n and d and d["value"] and n["unit"] == d["unit"]:
                    v = n["value"] / d["value"] * 100
                    items.append({"kind": "margin", "metric": f"{CONCEPT_NAMES[c]} as % of revenue from operations", "to_period": p, "from_period": None,
                                  "unit": n["unit"], "change_pct": round(v, 2), "from_value": d["value"], "to_value": n["value"],
                                  "formula": f"{n['value']:,} ÷ {d['value']:,} = {v:.2f}%", "citations": [_cite(n), _cite(d)]})
    # Always hand over the full-year figures. Otherwise the model picks one from the excerpts,
    # where the first column is often a quarter or half year.
    reported = [{"metric": CONCEPT_NAMES[c], "period": p, "value": f["value"], "unit": f["unit"], "citations": [_cite(f)]}
                                 for c in concepts for p, f in sorted(facts[c].items()) if not items or p in asked]
    return {"method": "deterministic_python", "items": items, "missing": missing, "available": available, "reported": reported, "note": note}


def prompt_block(calc: Dict[str, Any]) -> str:
    """The same results as text for the model, which is told to copy and not compute."""
    lines = []
    last_margin: Dict[str, float] = {}
    for c in calc.get("items", []):
        cites = " ".join(f"[{x['source_id']}, Page {x['page']}]" for x in c["citations"])
        span = f"{c['from_period']} -> {c['to_period']}" if c["from_period"] else c["to_period"]
        amounts = (f"{c['from_value']:,} -> {c['to_value']:,} {c['unit']}, absolute change {c['abs_change']:+,} {c['unit']}; "
                   if c["kind"] == "growth" else "")
        trend = ""
        if c["kind"] == "margin":
            before = last_margin.get(c["metric"])
            if before is not None:
                d = c["change_pct"] - before
                trend = f" ({'up' if d > 0 else 'down' if d < 0 else 'flat'} from {before:.2f}% the year before)"
            last_margin[c["metric"]] = c["change_pct"]
        elif c["change_pct"]:
            trend = " (increase)" if c["change_pct"] > 0 else " (decrease)"
        lines.append(f"- {c['metric']} {span}: {amounts}{c['formula']}{trend} {cites}")
    out = ""
    if lines:
        out += "VERIFIED CALCULATIONS (computed in Python from cited tables; copy exactly, do not recompute, and describe direction as stated):\n" + "\n".join(lines) + "\n"
    if calc.get("reported"):
        out += "FULL-YEAR FIGURES REPORTED (the only ones to quote for a fiscal year; other columns in the excerpts may be part-years):\n" + "\n".join(
            f"- {r['metric']} {r['period']}: {r['value']:,} {r['unit']} [{r['citations'][0]['source_id']}, Page {r['citations'][0]['page']}]" for r in calc["reported"]) + "\n"
    if calc.get("note"):
        out += f"NOTE: {calc['note']}\n"
    if calc.get("missing"):
        out += ("NOT REPORTED IN THIS FILING: " + "; ".join(calc["missing"]) + ". Say so plainly, and do not estimate. "
                f"Years reported: {', '.join(calc.get('available', [])) or 'none found'}.\n")
    return out


def fact_sources(calc: Dict[str, Any], processed_dir: Optional[Path], ipo_id: str, scope: str) -> List[Dict[str, Any]]:
    """Records behind a calculation or comparison, so its citations always resolve to visible evidence."""
    wanted = {x["source_id"] for c in calc.get("items", []) + calc.get("reported", []) for x in c["citations"]}
    out = []
    for doc, d in find_filings(processed_dir, ipo_id).items() if wanted else []:
        for t in json.loads((d / "tables.json").read_text(encoding="utf-8")):
            if t["table_id"] in wanted:
                rows = [" | ".join(str(c).strip() for c in r if c) for r in t["rows"]]
                out.append({"source_id": t["table_id"], "page": t["page"], "document_type": doc, "ipo_id": ipo_id,
                            "company": t.get("company"), "content_type": "table", "section_path": "Financial statements",
                            "text": "\n".join(r for r in rows if r)})
    report = cached_comparison(processed_dir, ipo_id) if scope == "comparative" else None
    risks = {r["source_id"] for r in report["risk_factors"]["added"] if r.get("source_id")} if report else set()
    if risks:
        for c in json.loads((find_filings(processed_dir, ipo_id)["RHP"] / "text_chunks.json").read_text(encoding="utf-8")):
            if c["chunk_id"] in risks:
                out.append({"source_id": c["chunk_id"], "page": c["page"], "document_type": "RHP", "ipo_id": ipo_id, "company": c.get("company"),
                            "content_type": "text", "section_path": c.get("section_path") or "Risk factors", "text": c["text"]})
    return out
