"""
Reads the filing's own profit and loss statement and balance sheet from page text.

These are the figures every other table should agree with. A prospectus also prints
tables for subsidiaries, associates and pro forma results with the same row labels,
so figures.py uses these statements to tell which tables to ignore.
"""
import re
from typing import Any, Dict, List, Optional

from .figures import strict_concept

# A narrow column can break a month in two ("Marc" / "h 31, 2026"), so spaces are allowed inside it
_MONTHS = "|".join(r"\s?".join(m) for m in "January February March April May June July August September October November December".split())
_TITLES = {"profit_and_loss": r"profit (?:and|&) loss", "balance_sheet": r"assets (?:and|&) liabilities|balance sheet|financial position"}
_OTHER_ENTITY = re.compile(r"pro ?-?forma|standalone|subsidiar|associate|joint venture|holding company", re.I)
_PERIOD = re.compile(rf"\b(?:(?:\d{{1,2}}(?:st|nd|rd|th)\s+)?({_MONTHS})(?:\s+\d{{1,2}}\b(?!\d))?\s*,?|fiscal(?: year)?|fy)\s*(20\d{{2}})\b", re.I)
_NUMBER = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?|[-–—]")
_MIN_CONCEPTS = {"profit_and_loss": 2, "balance_sheet": 1}


def _numbers(line: str) -> Optional[List[str]]:
    parts = line.split()
    return parts if parts and all(_NUMBER.fullmatch(p) for p in parts) else None


def _is_amount(line: str) -> bool:
    nums = _numbers(line)
    return bool(nums) and any(re.search(r"\d,\d{2}|\.\d", n) for n in nums)


def _read(lines: List[str]) -> Optional[List[List[str]]]:
    """[header, rows...] or None when the columns can't be tied to periods with certainty."""
    first = next((i for i, ln in enumerate(lines) if _is_amount(ln)), None)
    if first is None:
        return None
    header = " ".join(lines[:first])
    header = header[header.lower().find("particulars") + 11:] if "particulars" in header.lower() else header
    periods = [f"{''.join(m.group(1).split()).title()} {m.group(2)}" if m.group(1) else f"Fiscal {m.group(2)}" for m in _PERIOD.finditer(header)]
    n = len(periods)
    if n < 2 or len(set(periods)) != n or n != len(re.findall(r"\b20\d{2}\b", header)):
        return None
    rows, label, i = [], [], first
    label = [ln for ln in lines[max(0, first - 3):first] if not _numbers(ln)]
    while i < len(lines):
        values: List[str] = []
        while i < len(lines) and _numbers(lines[i]):
            values += _numbers(lines[i])
            i += 1
        if values:
            if len(values) == n + 1 and re.fullmatch(r"\d{1,2}", values[0]):
                values = values[1:]  # a note reference
            # A heading can sit directly above a label, and a long label wraps, so try the nearest line first
            name = next((" ".join(label[-k:]) for k in (1, 2, 3) if label and strict_concept(" ".join(label[-k:]))
                         and not label[-k:][0][0].islower()), None)  # a small first letter means the label began higher up
            if name and re.search(r"comprehensive", " ".join(label[-3:]), re.I):
                name = None  # the end of "Total comprehensive profit/(loss) for the year"
            if name and len(values) == n:
                rows.append([name] + values)
            label = []
            continue
        label.append(lines[i])
        i += 1
    return [["Particulars"] + periods] + rows


_UNIT_LINE = re.compile(r"(?:₹|rs\.?|inr)?\s*(?:in\s+)?(?:₹\s*)?(?:million|lakhs?|crores?|%|times)", re.I)


def tables_without_rows(pages: List[str], tables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Tables where only the heading was found, because the rows below have no ruled lines: [{'page', 'kind': 'tx', 'rows'}].
    The rows are read from the page text instead.
    """
    out = []
    for number in sorted({t["page"] for t in tables if t["kind"] == "t" and t["rows"] and len(t["rows"]) <= 7
                          and not any(_is_amount(re.sub(r"\s+", " ", str(c)).strip()) for r in t["rows"] for c in r if c)}):
        text = pages[number - 1]
        begin = re.search(r"(?m)^\s*(?:particulars|kpi|metrics?)\s*$", text, re.I)
        if not begin:
            continue
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in text[begin.start():].split("\n")]
        lines = [ln for ln in lines if ln and not _UNIT_LINE.fullmatch(ln) and ln.lower() != "unit"]
        first = next((i for i, ln in enumerate(lines) if _is_amount(ln)), 0)
        # "Fiscal / 2026 / 2025 / 2024": the word covers every year below it
        heading = re.sub(r"\bfiscals?((?:\s+20\d{2})+)", lambda m: " ".join(f"Fiscal {y}" for y in m.group(1).split()), " ".join(lines[:first]), flags=re.I)
        rows = _read([heading, lines[first - 1]] + lines[first:]) if first > 1 else None
        seen: Dict[Optional[str], List[str]] = {}
        # One label with two sets of values means several entities are listed, so neither is safe to use
        if rows and len(rows) > 1 and all(seen.setdefault(strict_concept(r[0]), r[1:]) == r[1:] for r in rows[1:]):
            out.append({"page": number, "kind": "tx", "rows": rows})
    return out


def find_statements(pages: List[str]) -> List[Dict[str, Any]]:
    """The first readable profit and loss statement and balance sheet: [{'page', 'kind': 'st', 'rows'}]."""
    found: Dict[str, Dict[str, Any]] = {}
    for number, text in enumerate(pages, 1):
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in (text or "").split("\n")]
        lines = [ln for ln in lines if ln]
        title = " ".join(lines[:5])[:220]
        if not re.search(r"statement|summary|balance sheet", title, re.I) or _OTHER_ENTITY.search(title):
            continue
        for kind, pattern in _TITLES.items():
            if kind in found or not re.search(pattern, title, re.I):
                continue
            rows = _read(lines)
            if rows and len({strict_concept(r[0]) for r in rows[1:]}) >= _MIN_CONCEPTS[kind]:
                found[kind] = {"page": number, "kind": "st", "rows": rows}
        if len(found) == len(_TITLES):
            break
    return list(found.values())
