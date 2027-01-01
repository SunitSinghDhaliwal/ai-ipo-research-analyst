"""
Checks a generated answer against the evidence it was given. No LLM involved.

Two questions per answer:
  1. Does every citation point at a source that was retrieved, on the right page?
  2. Does every material number appear in the source cited beside it?

It proves that figures were copied faithfully. It does not prove that the
surrounding sentence interprets them correctly, and the UI says so.
"""
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

CITATION = re.compile(r"[\[【](?:source:\s*)?([^\[\]【】]*?\bpage:?\s*\d+[^\[\]【】]*)[\]】]", re.I)
_BARE_ID = r"[A-Za-z]\w*_p\d+_(?:c|tx?|st)\d+"  # some models cite the source ID without a page
CITATION = re.compile(CITATION.pattern + rf"|[\[【](?:source:\s*)?({_BARE_ID}(?:\s*[,;]\s*{_BARE_ID})*)\s*[\]】]", re.I)
_PAIR = re.compile(r"([A-Za-z][\w\-]*_[\w\-]+)\s*,?\s*(?:page:?\s*(\d+))?", re.I)
_NUMBER = re.compile(r"(?<![\w.])\(?[-+−]?\d[\d,]*(?:\.\d+)?\)?\s*%?")
_SCALES = (1, 10, 0.1, 100, 0.01, 1000, 0.001)  # million <-> crore / lakh / billion


def _to_float(token: str) -> Optional[float]:
    s = re.sub(r"[^\d.]", "", token).rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def _numbers(text: str) -> Set[float]:
    return {v for v in (_to_float(m) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text or "")) if v is not None}


def material_numbers(text: str) -> List[str]:
    """Amounts, percentages and ratios. Years, dates and small counts are skipped."""
    text = re.sub(r"\b(?:\d{1,2}\s+)?(?:january|february|march|april|may|june|july|august|september|october|november|december)"
                  r"\s+\d{1,2}(?:,\s*\d{4})?", " ", text, flags=re.I)
    text = re.sub(r"\b(?:fy|fiscal)\s*'?\d{2,4}(?:\s*[-–]\s*\d{2,4})?", " ", text, flags=re.I)
    text = re.sub(r"(?m)^\s*(?:\d{1,2}[.)]|#+)\s", " ", text)
    text = re.sub(r"\b(?:pages?|pp?\.)\s*:?\s*\d+(?:\s*(?:,|and|&|[-–‑])\s*\d+)*", " ", text, flags=re.I)
    text = re.sub(r"[×x*]\s*100\b(?!\s*%)", " ", text)  # the constant in a percentage formula
    found = []
    for m in _NUMBER.finditer(text):
        tok = m.group().strip()
        value = _to_float(tok)
        if value is None or re.fullmatch(r"\(?(19|20)\d{2}\)?", tok):
            continue
        if "%" in tok or "." in tok or "," in tok.strip(",") or value >= 100:
            found.append(tok.strip("(), "))
    return found


def _matches(token: str, pool: Iterable[float], scaled: bool) -> bool:
    value = _to_float(token)
    if value is None:
        return False
    digits = re.sub(r"[^\d.]", "", token).rstrip(".")
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    tol = 0.5 * 10 ** -decimals + 1e-9
    if decimals == 0 and "%" not in token:
        tol = 0.5 + 1e-9
    for p in pool:
        if abs(p - value) <= tol:
            return True
        # Unit conversions only for large-looking figures, otherwise small numbers match by accident
        if scaled and "%" not in token and len(digits.replace(".", "")) >= 4:
            if any(abs(p * k - value) <= tol for k in _SCALES[1:]):
                return True
    return False


_BIG = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(lakh\s+crore|trillion|billion|tn|bn)\b", re.I)
_IN_MILLIONS = {"b": 1e3, "t": 1e6, "l": 1e6}


def _restated(amount: str, unit: str, pool: Iterable[float]) -> bool:
    """'₹1.47 trillion' for a filing that prints 1,468,853 (million) or 146,885.3 (crore), to the digits written."""
    factor = _IN_MILLIONS[unit[0].lower()]
    digits = amount.replace(",", "")
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    if len(digits.replace(".", "").strip("0")) < 2 and float(digits) < 100:
        return False  # "2 billion" is too rough to tie to one figure
    want, tol = float(digits) * factor, 0.5 * 10 ** -decimals * factor
    return any(abs(p * k - want) <= tol for p in pool for k in (1, 10) if not (p == int(p) and 1900 <= p < 2100))


def _flatten(obj: Any) -> Set[float]:
    if isinstance(obj, dict):
        return set().union(*[_flatten(v) for v in obj.values()]) if obj else set()
    if isinstance(obj, (list, tuple)):
        return set().union(*[_flatten(v) for v in obj]) if obj else set()
    if isinstance(obj, bool) or obj is None:
        return set()
    if isinstance(obj, (int, float)):
        return {abs(float(obj))}
    return _numbers(str(obj))


def parse_citations(text: str) -> List[Tuple[str, Optional[int]]]:
    out = []
    for found in CITATION.findall(text or ""):
        block = found[0] or found[1]
        pages = re.findall(r"page:?\s*(\d+)", block, re.I)
        pairs = _PAIR.findall(block)
        for i, (sid, page) in enumerate(pairs):
            page = page or (pages[min(i, len(pages) - 1)] if pages else None)
            out.append((sid, int(page) if page else None))
    return out


_PART_YEAR_WORDS = re.compile(r"month|quarter|period|june|september|december|half|annuali[sz]ed|[69]M\b|H1\b|Q[1-4]\b", re.I)


def part_year_as_full_year(line: str, part_years: List[Dict[str, Any]]) -> List[str]:
    """'FY2026 revenue was 11,817.81' when 11,817.81 is the figure for the quarter to June 2026."""
    if not part_years or _PART_YEAR_WORDS.search(line) or not re.search(r"\b(?:fy|fiscal|financial year)\b|\bfy\s*'?\d", line, re.I):
        return []
    stated = {_to_float(t) for t in material_numbers(line) if "%" not in t}
    return [f"{p['value']:,} is {p['metric'].lower()} for part of a year ({p['period']}), not a full year"
            for p in part_years if abs(p["value"]) >= 10 and abs(p["value"]) in stated]


def verify_answer(answer: str, sources: List[Dict[str, Any]], calculation: Any = None,
                  part_years: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    by_id = {str(s.get("source_id")): s for s in sources}
    src_numbers = {sid: _numbers(s.get("full_text") or s.get("text", "")) for sid, s in by_id.items()}
    all_numbers = set().union(*src_numbers.values()) if src_numbers else set()
    calc_numbers = _flatten(calculation)

    citations_total = citations_valid = numbers_total = numbers_verified = 0
    issues: List[Dict[str, str]] = []

    for line in (answer or "").splitlines():
        cited = parse_citations(line)
        for sid, page in cited:
            citations_total += 1
            src = by_id.get(sid)
            if src is None:
                issues.append({"type": "unknown_source", "detail": f"{sid} was not among the retrieved sources"})
            elif page is not None and str(src.get("page")) != str(page):
                issues.append({"type": "wrong_page", "detail": f"{sid} is on page {src.get('page')}, not {page}"})
            else:
                citations_valid += 1
        cited_ids = [sid for sid, _ in cited if sid in by_id]
        pool = set().union(*[src_numbers[s] for s in cited_ids]) if cited_ids else all_numbers
        text = CITATION.sub(" ", line)
        issues += [{"type": "part_year", "detail": d} for d in part_year_as_full_year(text, part_years or [])]
        for m in reversed(list(_BIG.finditer(text))):
            if _restated(m.group(1), m.group(2), pool | calc_numbers):
                numbers_total += 1
                numbers_verified += 1
                text = text[:m.start()] + " " + text[m.end():]
        for tok in material_numbers(text):
            numbers_total += 1
            if _matches(tok, pool, True) or _matches(tok, calc_numbers, False):
                numbers_verified += 1
            elif cited_ids and _matches(tok, all_numbers, True):
                issues.append({"type": "misattributed_number", "detail": f"{tok} is in the evidence, but not in the source cited beside it"})
            else:
                issues.append({"type": "unsupported_number", "detail": f"{tok} does not appear in the evidence"})

    if citations_total == 0 and numbers_total == 0:
        status = "not_applicable"
    elif issues:
        status = "needs_review"
    elif citations_total == 0:
        status = "uncited"
    else:
        status = "verified"
    return {
        "status": status,
        "citations_total": citations_total, "citations_valid": citations_valid,
        "numbers_total": numbers_total, "numbers_verified": numbers_verified,
        "issues": issues[:20],
    }
