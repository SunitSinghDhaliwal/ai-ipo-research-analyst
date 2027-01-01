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


def _headings(rows: List[List[Any]]) -> Dict[int, str]:
    """Column headings from the rows above the first count, or {} when these aren't a litigation table's."""
    headings: Dict[int, str] = {}
    for r in rows:
        if sum(1 for c in r if _text(c)) == 1 and _text(r[0]) and not re.search(r"name|categor|entit|individual", _text(r[0]), re.I) and headings:
            continue  # a group title such as "Company"
        if headings and sum(1 for c in r if _text(c)) == 1 and not _text(r[0]) and not any(_text(c) and i in headings for i, c in enumerate(r)):
            continue  # the same title, drawn one column to the right
        for i, c in enumerate(r):
            if i and _text(c):
                headings[i] = f"{headings.get(i, '')} {_text(c)}".strip()
    joined = " ".join(headings.values()).lower()
    if "criminal" not in joined or "tax" not in joined or len(headings) < _MIN_VALUES:
        return {}
    if re.search(r"\bnil\b|\bn/?a\b", joined):
        return {}  # several parties merged into one cell
    return headings


def read_summary(rows: List[List[Any]]) -> List[Dict[str, Any]]:
    """[{'party', 'counts': {heading: value}}], or [] for any other table or an unclear layout."""
    first = next((i for i, r in enumerate(rows) if _values(r)), None)
    headings = _headings(rows[:first]) if first else {}
    if not headings:
        return []
    order = sorted(headings)
    out: List[Dict[str, Any]] = []
    group = next((_text(r[0]) for r in reversed(rows[:first]) if _text(r[0]) and sum(1 for c in r if _text(c)) == 1), "")
    if re.search(r"name|categor|entit|individual", group, re.I):
        group = ""
    # Where a full row sits exactly under the headings, a shorter row can be read by position too
    aligned = any([c for c, _ in _values(r)] == order for r in rows[first:])
    for r in rows[first:]:
        label, values = _text(r[0]), _values(r)
        if values:
            if len(values) == len(order):
                counts = {headings[c]: v for c, (_, v) in zip(order, values)}
            elif (aligned and len(values) == len(order) - 1 and all(c in headings for c, _ in values)
                  and "disciplinary" in next(headings[c] for c in order if c not in dict(values)).lower()):  # applies to promoters only
                counts = {**{headings[c]: "" for c in order}, **{headings[c]: v for c, v in values}}
            else:
                counts = None  # a cell is missing or shifted: say so rather than report part of a row
            party = label if not group or group.lower().rstrip("s*^#") in label.lower() else f"{group}: {label}"
            out.append({"party": party, "counts": counts})
        elif sum(1 for c in r if _text(c)) == 1:
            group = label or next(_text(c) for c in r if _text(c))
    return out


_READ_FROM_TEXT = "Party (read from the page text)"
_PARTY = re.compile(r"\b(?:by|against)\s+(?:the|our|all|members|key|senior)?\b", re.I)


def tables_from_text(pages: List[str], tables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    The summary rebuilt from page text, for tables whose cells were merged or lost: [{'page', 'kind', 'rows'}].

    The text lists each party and then one value per column, so a row is only used when
    it has exactly as many values as the table has headings.
    """
    start = next((n for n, t in enumerate(pages, 1) if n > 10 and has_litigation_table(t)), None)
    if start is None:
        return []
    near = [t for t in tables if t["page"] in (start, start + 1)]
    already = [s for t in near for s in read_summary(t["rows"])]
    first_counts = lambda rows: next((i for i, r in enumerate(rows) if _values(r)), len(rows))
    headings = next(filter(None, (_headings(t["rows"][:first_counts(t["rows"])]) for t in near)), None)
    if not headings or (already and all(s["counts"] is not None for s in already)):
        return []
    names = [headings[c] for c in sorted(headings)]
    out, read = [], 0
    for n in (start, start + 1):
        text = re.sub(r"\bnot\s+applicable\b", "N.A.", pages[n - 1] if n <= len(pages) else "", flags=re.I)
        rows, label, values = [], [], []
        for line in [ln.strip() for ln in text.split("\n") if ln.strip()] + ["end"]:
            if _VALUE.fullmatch(line):
                values.append(line)
                continue
            if values:
                party = " ".join(label)
                found = list(_PARTY.finditer(party))
                if found and len(party) - found[-1].start() < 90 and len(values) == len(names):
                    rows.append([party[found[-1].start():]] + values)
                label, values = [], []
            label = (label + [line])[-4:]
        if rows:
            out.append({"page": n, "kind": "tx", "rows": [[_READ_FROM_TEXT] + names] + rows})
            read += len(rows)
    return out if read > sum(s["counts"] is not None for s in already) else []


def _is_total(heading: str) -> bool:
    return bool(re.search(r"aggregate|amount", heading, re.I))


def summary_text(summary: List[Dict[str, Any]]) -> str:
    """One line per party, non-nil counts first, so nothing has to be counted along a row."""
    lines = []
    for s in summary:
        if s["counts"] is None:
            lines.append(f"- {s['party']}: not readable here, see the page")
            continue
        some = [f"{h}: {v}" for h, v in s["counts"].items() if re.match(r"\d", v) and v.strip("0.,") and not _is_total(h)]
        none = [h for h, v in s["counts"].items() if re.match(r"nil|[-–—]|0$", v, re.I) and not _is_total(h)]
        blank = [h for h, v in s["counts"].items() if not v]
        line = f"- {s['party']}: " + ("; ".join(some) if some else "nil or not applicable in every column")
        if some and none:
            line += f". Nil: {', '.join(none)}"
        if blank:
            line += f". Left blank in the table: {', '.join(blank)}"
        total = next(((h, v) for h, v in s["counts"].items() if _is_total(h) and re.match(r"\d", v) and v.strip("0.,")), None)
        if total:
            unit = re.search(r"₹\s*(?:in\s*)?(million|lakhs?|crores?|billion)|in ₹\s*(million|lakhs?|crores?|billion)", total[0], re.I)
            line += f". {TOTAL_LABEL if len(some) > 1 else 'Amount:'} {total[1]}" + (f" (₹ {(unit.group(1) or unit.group(2)).lower()})" if unit else "")
        lines.append(line)
    return "\n".join(lines)


_SHORT = [("disciplinary", "disciplinary"), ("criminal", "criminal"), (r"\btax", "tax"), ("statutory|regulat", "statutory or regulatory"),
          ("non.?material", "non-material civil"), ("other.*(?:litigation|proceeding)", "other material"), ("civil|material", "material civil")]


def _count(value: str) -> str:
    return re.match(r"[\d,.]+", value).group().rstrip(".,")  # without footnote marks: "34(1)" is 34


_KINDS = {"criminal": r"criminal", "tax": r"tax", "statutory or regulatory": r"statutory|regulatory"}
_PARTIES = {"company": r"compan", "director": r"director", "promoter": r"promoter", "subsidiar": r"subsidiar", "kmp": r"kmps?\b|key manag"}
_DENIED = re.compile(r"\b(?:no|zero|nil|not any)\b((?:(?!\bno\b)[^.;:|()\d]){0,120}?)\b(against|by)\s+(?:the\s+|our\s+|its\s+|any\s+)?([^.;:,|(\[]{3,60})", re.I)


def denied_cases(answer: str, company_slugs: List[str]) -> List[str]:
    """Sentences that say a party has no cases of a kind when the table in the same answer lists some."""
    listed: Dict[Tuple[str, str], str] = {}
    for side, party, cell in re.findall(r"(?m)^\| (Against|By) our ([^|]+?) \| (\d[^|]*?) \|", answer):
        for part in cell.split(", "):
            count, _, kind = part.partition(" ")
            for name, pattern in _PARTIES.items():
                if re.match(pattern, party, re.I):
                    listed[(side.lower() + name, kind)] = f"{count} {kind} ({side.lower()} our {party})"
    out = []
    for line in answer.split("\n") if listed else []:
        if line.startswith("|"):
            continue
        for m in _DENIED.finditer(re.sub(r"\*+", "", line)):
            what, side, party = m.groups()
            if re.search(r"\b(?:material|other|further|specific)\b", what, re.I):
                continue  # "no material tax cases" can be true beside three small ones
            slug = re.sub(r"[^a-z0-9]+", "_", party.lower())
            name = "company" if any(s and slug.startswith(s) for s in company_slugs) else next((n for n, p in _PARTIES.items() if re.match(p, party, re.I)), None)
            out += [f"\"{m.group(0).strip()}\" doesn't match the filing's table, which lists {listed[(side.lower() + name, kind)]}"
                    for kind, pattern in _KINDS.items() if name and re.search(rf"\b(?:{pattern})\b", what, re.I) and (side.lower() + name, kind) in listed]
    return list(dict.fromkeys(out))


def markdown_table(parts: List[Dict[str, Any]]) -> str:
    """The summary as a cited table for the reader, one row per party, so no model has to copy it."""
    unit, rows, nil = "", [], []
    cites = [f"[{p['table'].get('table_id') or p['table'].get('chunk_id')}, Page {p['table'].get('page')}]" for p in parts]
    clean = lambda party: re.sub(r"[*^#]+", "", party).strip()
    for s, cite in [(s, c) for p, c in zip(parts, cites) for s in p["summary"]]:
        if s["counts"] is None:
            rows.append(f"| {clean(s['party'])} | Couldn't be read by column. See the page. | – | {cite} |")
            continue
        cases, amount = [], "–"
        for heading, value in s["counts"].items():
            if not (re.match(r"\d", value) and _count(value).strip("0.,")):
                continue
            if _is_total(heading):
                amount = _count(value)
                found = re.search(r"(million|lakh|crore|billion)", heading, re.I)
                unit = f" (₹ {found.group(1).lower()})" if found else unit
            else:
                name = next((short for pattern, short in _SHORT if re.search(pattern, heading, re.I)), heading)
                cases.append(f"{_count(value)} {name}")
        if cases:
            rows.append(f"| {clean(s['party'])} | {', '.join(cases)} | {amount if amount == '–' or len(cases) == 1 else amount + ' in total'} | {cite} |")
        else:
            nil.append(clean(s["party"]))
    if not rows:
        return f"**No open cases are listed.** The filing's litigation summary shows nil or not applicable for every party {cites[0]}."
    out = [f"| Party | Open cases | Amount{unit} | Source |", "|---|---|---|---|"] + rows
    if nil:
        out.append(f"\nNil or not applicable: {'; '.join(nil)} {' '.join(cites)}.")
    return "\n".join(out)


TOTAL_LABEL = "One total for all of these together, not for any single kind:"


def _found(read: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]) -> Dict[str, Any]:
    parts = [{"table": t, "summary": s, "text": summary_text(s)} for t, s in read if s]
    return {"table": parts[0]["table"], "parts": parts, "text": "\n".join(p["text"] for p in parts), "markdown": markdown_table(parts)}


def find_summary(tables: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """{'table', 'text'} for the first litigation summary among these tables, with its continuation on the next page."""
    from_text = [t for t in tables if (t.get("rows") or [[None]])[0][0] == _READ_FROM_TEXT]
    if from_text:
        return _found([(t, read_summary(t["rows"])) for t in from_text])
    for n, t in enumerate(tables):
        summary = read_summary(t.get("rows") or [])
        if summary:
            read = [(t, summary)] + [(more, read_summary(more.get("rows") or [])) for more in tables[n + 1:n + 4]
                                     if more["page"] in (t["page"], t["page"] + 1)]
            summary = [s for _, found in read for s in found]
            if sum(s["counts"] is not None for s in summary) < len(summary) / 2:
                return None
            return _found(read)
    return None
