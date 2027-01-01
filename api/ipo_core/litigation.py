"""
Reads the litigation summary table that every prospectus carries.

As plain text its cells run together ("Nil 3 1 Not applicable 1 1 8.38"), and a model
counting along them puts numbers under the wrong heading. Here each value keeps its column.
"""
import re
from typing import Any, Dict, List, Optional, Tuple

HEADER = re.compile(r"criminal\s+proceedings?.{0,80}?tax\s+(?:proceedings?|matters?|cases?|claims?).{0,120}?(?:statutory|regulatory)", re.I)
_VALUE = re.compile(r"(?:nil|na|n/a|n\.a\.?|not applicable|not quantifiable|not ascertainable|unascertainable|[-–—]|\d[\d,]*(?:\.\d+)?)[\s*^#@$&]*(?:\(\d\)[\s*^#@$&]*)*", re.I)
_MIN_VALUES = 3


def has_litigation_table(text: str) -> bool:
    return bool(HEADER.search(" ".join((text or "").split())))


def _text(cell: Any) -> str:
    return re.sub(r"\s+", " ", str(cell or "")).strip()


def _values(row: List[Any]) -> List[Tuple[int, str]]:
    """(column, value) for each count in a row, or [] when it isn't a row of counts."""
    cells = [(i, _text(c)) for i, c in enumerate(row) if i and _text(c)]
    return cells if len(cells) >= _MIN_VALUES and all(_VALUE.fullmatch(c) for _, c in cells) else []


def read_summary(rows: List[List[Any]]) -> List[Dict[str, Any]]:
    """[{'party', 'counts': {heading: value}}], or [] for any other table or an unclear layout."""
    first = next((i for i, r in enumerate(rows) if _values(r)), None)
    if not first:
        return []
    headings: Dict[int, str] = {}
    for r in rows[:first]:
        if sum(1 for c in r if _text(c)) == 1 and _text(r[0]) and not re.search(r"name|categor|entit|individual", _text(r[0]), re.I) and headings:
            continue  # a group title such as "Company"
        if headings and sum(1 for c in r if _text(c)) == 1 and not _text(r[0]) and not any(_text(c) and i in headings for i, c in enumerate(r)):
            continue  # the same title, drawn one column to the right
        for i, c in enumerate(r):
            if i and _text(c):
                headings[i] = f"{headings.get(i, '')} {_text(c)}".strip()
    joined = " ".join(headings.values()).lower()
    if "criminal" not in joined or "tax" not in joined or len(headings) < _MIN_VALUES:
        return []
    if re.search(r"\bnil\b|\bn/?a\b", joined):
        return []  # several parties merged into one cell
    order = sorted(headings)
    out: List[Dict[str, Any]] = []
    group = next((_text(r[0]) for r in reversed(rows[:first]) if _text(r[0]) and sum(1 for c in r if _text(c)) == 1), "")
    if re.search(r"name|categor|entit|individual", group, re.I):
        group = ""
    for r in rows[first:]:
        label, values = _text(r[0]), _values(r)
        if values:
            if len(values) == len(order):
                counts = {headings[c]: v for c, (_, v) in zip(order, values)}
            else:
                counts = None  # a cell is missing or shifted: say so rather than report part of a row
            party = label if not group or group.lower().rstrip("s*^#") in label.lower() else f"{group}: {label}"
            out.append({"party": party, "counts": counts})
        elif sum(1 for c in r if _text(c)) == 1:
            group = label or next(_text(c) for c in r if _text(c))
    return out


def summary_text(summary: List[Dict[str, Any]]) -> str:
    """One line per party, non-nil counts first, so nothing has to be counted along a row."""
    lines = []
    for s in summary:
        if s["counts"] is None:
            lines.append(f"- {s['party']}: not readable here, see the page")
            continue
        some = [f"{h}: {v}" for h, v in s["counts"].items() if re.match(r"\d", v) and v.strip("0.,")]
        none = [h for h, v in s["counts"].items() if re.match(r"nil|[-–—]|0$", v, re.I)]
        lines.append(f"- {s['party']}: " + ("; ".join(some) if some else "nil or not applicable in every column") + (f". Nil: {', '.join(none)}" if some and none else ""))
    return "\n".join(lines)


def find_summary(tables: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """{'table', 'text'} for the first litigation summary among these tables, with its continuation on the next page."""
    for n, t in enumerate(tables):
        summary = read_summary(t.get("rows") or [])
        if summary:
            for more in tables[n + 1:n + 4]:
                if more["page"] in (t["page"], t["page"] + 1):
                    summary += read_summary(more.get("rows") or [])
            if sum(s["counts"] is not None for s in summary) < len(summary) / 2:
                return None
            return {"table": t, "text": summary_text(summary)}
    return None
