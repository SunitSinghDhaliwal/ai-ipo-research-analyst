"""
Reads reported figures out of extracted prospectus tables.

Design rule: a value is only returned when its column can be tied to a period
printed in the table. Anything ambiguous is dropped, because a missing figure
leads to a refusal while a mislabelled one leads to a confident wrong answer.
"""
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_MONTH_COUNTS = {"three": 3, "six": 6, "nine": 9}
_MAX_HEADER_ROWS = 7


def parse_number(cell: Any) -> Optional[float]:
    """'1,234.5' -> 1234.5, '(69.47)' -> -69.47, otherwise None."""
    s = re.sub(r"₹|\brs\.?|,|%|\s", "", str(cell if cell is not None else ""), flags=re.I)
    if re.fullmatch(r"\(\d+(\.\d+)?\)", s):
        return -float(s[1:-1])
    return float(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else None


def _is_bare_year(cell: Any) -> bool:
    return bool(re.fullmatch(r"(19|20)\d{2}", str(cell or "").strip()))


def parse_period(text: str) -> Optional[str]:
    """
    'Fiscal 2026', 'FY26', 'March 31, 2026' -> 'FY2026'
    'six months period ended September 30, 2024' -> '6M Sep 2024'
    Partial periods get their own label so they never mix with full years.
    """
    t = re.sub(r"\s+", " ", text or "").strip().lower()
    span = re.search(r"\b(20\d{2})\s*[-–]\s*(\d{2})\b(?!\d)", t)
    years = re.findall(r"\b20\d{2}\b", t)
    if span:
        year = 2000 + int(span.group(2))
    elif years:
        if len(set(years)) > 1:
            return None
        year = int(years[0])
    else:
        short = re.search(r"\b(?:fy|fiscal)\s*'?(\d{2})\b", t)
        if not short:
            return None
        year = 2000 + int(short.group(1))

    month = re.search(rf"\b({MONTHS})\b", t)
    count = re.search(r"\b(three|six|nine|3|6|9)[\s-]*months?\b", t)
    if count or "quarter" in t:
        n = _MONTH_COUNTS.get(count.group(1), 0) or int(count.group(1)) if count else 3
        return f"{n}M {month.group(1)[:3].title() + ' ' if month else ''}{year}"
    if month and month.group(1) != "march":
        return f"{month.group(1)[:3].title()} {year}"
    return f"FY{year}"


def is_full_year(period: Optional[str]) -> bool:
    return bool(re.fullmatch(r"FY20\d{2}", period or ""))


def detect_unit(text: str) -> Optional[str]:
    """Currency scale stated in the text, or None when it is not stated."""
    m = re.search(
        r"(?:₹|rs\.?|inr|rupees)\s*(?:in\s*)?(million|crore|lakh|billion)s?\b"
        r"|\bin\s*(?:₹|rs\.?|inr)?\s*(million|crore|lakh|billion)s?\b",
        text or "", re.I)
    return f"₹ {(m.group(1) or m.group(2)).lower()}" if m else None


def filing_unit(texts: List[str]) -> str:
    """The scale a filing uses most, for tables that do not state their own."""
    counts: Counter = Counter()
    for t in texts:
        for a, b in re.findall(r"(?:₹|rs\.?)\s*in\s*(million|crore|lakh)|in\s*(?:₹|rs\.?)\s*(million|crore|lakh)", t or "", re.I):
            counts[(a or b).lower()] += 1
    return f"₹ {counts.most_common(1)[0][0]}" if counts else "₹ million"


def _filled(cell: Any) -> bool:
    return cell is not None and str(cell).strip() not in ("", "-")


def _is_data_row(row: List[Any]) -> bool:
    has_label = any(_filled(c) and re.search(r"[A-Za-z]{3}", str(c)) for c in row[:3])
    return has_label and any(
        _filled(c) and not _is_bare_year(c) and parse_number(c) is not None for c in row[1:])


def column_periods(rows: List[List[Any]]) -> Tuple[Dict[int, str], int]:
    """Map each column index to the period in its header. Returns (map, index of first data row)."""
    first_data = next((i for i, r in enumerate(rows[:_MAX_HEADER_ROWS + 1]) if _is_data_row(r)), None)
    if first_data is None:
        return {}, len(rows)
    header = rows[:first_data]
    periods: Dict[int, str] = {}
    for col in range(1, max((len(r) for r in rows), default=0)):
        own = [(i, str(r[col])) for i, r in enumerate(header) if col < len(r) and _filled(r[col])]
        text = " ".join(t for _, t in own)
        if re.fullmatch(r"\s*20\d{2}\s*", text):
            # A bare year: the qualifier ("six months ended") may sit in a merged cell above, to the left
            above = []
            for r in header[:own[0][0]]:
                left = [str(c) for c in r[1:col + 1] if _filled(c)]
                if left:
                    above.append(left[-1])
            text = " ".join(above + [text])
        p = parse_period(text)
        if p:
            periods[col] = p
    return periods, first_data


def row_values(row: List[Any], periods: Dict[int, str]) -> Dict[str, float]:
    """
    Amounts in a row keyed by period. Empty when the mapping is ambiguous.

    PDF extraction often puts a merged header cell one column away from its
    numbers, so values are matched by order when the counts agree, and by
    nearest column otherwise.
    """
    headers = sorted(periods.items())
    names = [p for _, p in headers]
    if not names or len(set(names)) != len(names):
        return {}  # the same year twice means several entities or bases side by side
    cells = []
    for col in range(1, len(row)):
        if _filled(row[col]) and "%" not in str(row[col]):
            v = parse_number(row[col])
            if v is not None:
                cells.append((col, v))
    if not cells:
        return {}
    if len(cells) == len(names):
        return {p: v for p, (_, v) in zip(names, cells)}
    if len(cells) % len(names) == 0:
        # Amount followed by sub-columns such as "% of total"
        k = len(cells) // len(names)
        if all(abs(v) <= 200 for i, (_, v) in enumerate(cells) if i % k):
            return {p: cells[i * k][1] for i, p in enumerate(names)}
        return {}
    if len(cells) > len(names):
        return {}
    out: Dict[str, float] = {}
    for col, v in cells:
        near = [p for c, p in headers if abs(c - col) <= 1]
        if len(near) != 1 or near[0] in out:
            return {}
        out[near[0]] = v
    return out


def row_label(row: List[Any]) -> str:
    """First descriptive cell, skipping serial numbers."""
    return next((str(c).strip() for c in row[:3] if _filled(c) and re.search(r"[A-Za-z]{2}", str(c))), "")


_LABELS = [
    ("revenue", r"(total )?revenue from operations( net)?"),
    ("total_income", r"total (income|revenue)"),
    ("ebitda", r"ebitda"),
    ("pbt", r"profit before tax( pbt)?"),
    ("pat", r"(net )?profit (after tax( pat)?|for the (period( fiscal)? year|year period|year|period))"),
    ("total_assets", r"total assets"),
    ("net_worth", r"net worth|total equity"),
    ("debt", r"total borrowings?"),
    ("gross_loans", r"total gross loans"),
    ("net_interest_income", r"net interest income"),
]
CONCEPT_NAMES = {
    "revenue": "Revenue from operations", "total_income": "Total income", "ebitda": "EBITDA",
    "pbt": "Profit before tax", "pat": "Profit after tax", "total_assets": "Total assets",
    "net_worth": "Net worth", "debt": "Total borrowings", "gross_loans": "Total gross loans",
    "net_interest_income": "Net interest income",
}


def strict_concept(label: str) -> Optional[str]:
    """Whole-label match, so 'PAT margin' or 'Revenue from exports' never count as the headline metric."""
    s = re.sub(r"\((?:\d+|₹[^)]*|in ₹[^)]*)\)", " ", label or "")
    s = re.sub(r"[^a-z ]", " ", s.lower())
    s = re.sub(r"\bloss\b|\brestated\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r" [a-i]$", "", s)
    return next((c for c, pat in _LABELS if re.fullmatch(pat, s)), None)


def annual_figures(tables: List[Dict[str, Any]], default_unit: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    {concept: {period: {value, unit, source_id, page, seen_in}}} for one filing.
    The same figure is normally printed in several tables; the most repeated value wins.
    """
    votes: Dict[Tuple[str, str], List[Tuple[float, str, str, int]]] = {}
    for t in tables:
        rows = t.get("rows") or []
        periods, start = column_periods(rows)
        if not periods:
            continue
        unit = detect_unit(" ".join(str(c) for r in rows[:start + 1] for c in r if c)) or default_unit
        for row in rows[start:]:
            concept = strict_concept(row_label(row))
            if not concept:
                continue
            for period, value in row_values(row, periods).items():
                votes.setdefault((concept, period), []).append((value, unit, t["table_id"], t["page"]))
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for (concept, period), seen in votes.items():
        ranked = Counter((v, u) for v, u, _, _ in seen).most_common(2)
        (value, unit), n = ranked[0]
        if len(ranked) > 1 and ranked[1][1] == n:
            continue  # the filing's tables disagree and neither value dominates
        src = next(s for s in seen if s[0] == value and s[1] == unit)
        out.setdefault(concept, {})[period] = {
            "value": value, "unit": unit, "source_id": src[2], "page": src[3], "seen_in": n, "candidates": len(seen)}
    return out
