"""
Turns an uploaded prospectus into the records the rest of the project uses.

read_pdf() runs in the visitor's browser (PyMuPDF on Pyodide), so the PDF never
leaves their device. build_records() runs on the server, on the page text and
tables the browser sends with each question. Apart from PyMuPDF inside
read_pdf(), this file uses only the standard library.
"""
import re
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from .figures import strict_concept
from .statements import find_statements, tables_without_rows
from .litigation import has_litigation_table, tables_from_text
from .sections import build_document_section_hierarchy
from .text_tables import extract_text_tables

MAX_PAGES = 1500
CHUNK_CHARS = 1000
CHUNK_OVERLAP = 150
_AMOUNT = re.compile(r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\b\d+\.\d+\b")
_MONTH_DATE = r"((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+20\d{2})"


class UnreadableFiling(ValueError):
    """The message is shown to the visitor as it is."""


# --------------------------------------------------
# What is this document?
# --------------------------------------------------

def detect_type(texts: List[str]) -> Optional[str]:
    """
    Filings refer to themselves constantly ("this Red Herring Prospectus"). Counting that is
    safer than the cover, where the title can be part of an image. An RHP also mentions its draft.
    """
    body = re.sub(r"\s+", " ", " ".join(texts)).lower()
    draft = len(re.findall(r"\bthis (?:updated )?draft red herring prospectus", body))
    final = len(re.findall(r"\bthis red herring prospectus", body))
    if max(draft, final) < 3:
        return None
    return "DRHP" if draft >= final else "RHP"


def detect_company(cover: str) -> Optional[str]:
    """The issuer's name is printed in capitals just above its Corporate Identity Number."""
    cover = re.sub(r"\((?:formerly|previously|earlier|erstwhile)[^)]*\)", "", cover, flags=re.I)
    lines = [re.sub(r"(?<=LIMITED)\d{1,2}$", "", re.sub(r"\s+", " ", ln).strip(" .")) for ln in cover.split("\n")]  # a footnote mark
    cin = next((i for i, ln in enumerate(lines) if re.match(r"(corporate identity n|cin\b)", ln, re.I)), None)
    name = re.compile(r"[A-Z0-9][A-Z0-9 &.,'’()/-]*\bLIMITED$")
    order = list(range(cin - 1, -1, -1)) if cin is not None else []
    for i in order + [i for i in range(len(lines)) if i not in order]:
        if not name.match(lines[i]) or ":" in lines[i]:
            continue
        found = lines[i]
        # A long name wraps: the line above is then also bare capitals
        if i and len(found.split()) < 3 and re.fullmatch(r"[A-Z][A-Z &.'’-]{3,}", lines[i - 1]) and "PROSPECTUS" not in lines[i - 1]:
            found = f"{lines[i - 1]} {found}"
        return " ".join(w if w in ("&",) or (len(w) <= 3 and w not in ("AND", "THE", "OF", "OIL")) else w.capitalize() for w in found.split())
    return None


def detect_date(texts: List[str]) -> Optional[str]:
    m = re.search(r"dated:?\s+" + _MONTH_DATE, " ".join(" ".join(texts[:3]).split()), re.I)
    if not m:
        return None
    return datetime.strptime(re.sub(r",", "", m.group(1)).title(), "%B %d %Y").strftime("%Y-%m-%d")


def check_readable(texts: List[str]) -> None:
    if len(texts) > MAX_PAGES:
        raise UnreadableFiling(f"This PDF has {len(texts):,} pages. The limit is {MAX_PAGES:,}.")
    if sum(len(t.strip()) for t in texts) < 200 * max(len(texts), 1):
        raise UnreadableFiling("This PDF looks scanned: its pages are images with little or no text. "
                               "Try the version on the SEBI, BSE or NSE website, which usually has real text.")
    if len(texts) < 50 or detect_type(texts) is None:
        raise UnreadableFiling("This doesn't look like a DRHP or RHP. Upload the full prospectus, not an abridged version or another document.")


# --------------------------------------------------
# Reading the PDF (browser)
# --------------------------------------------------

def _labels(text: str) -> List[str]:
    lines = [ln.strip() for ln in text.split("\n")]
    return [ln for ln in lines + [f"{a} {b}" for a, b in zip(lines, lines[1:])] if len(ln) < 70]


def has_headline_figure(text: str) -> bool:
    """Finding tables is slow, so it only runs on pages with a headline metric and several amounts."""
    return len(_AMOUNT.findall(text)) >= 8 and any(strict_concept(x) for x in _labels(text))


def _clean(rows: List[List[Any]]) -> List[List[Optional[str]]]:
    out = [[(re.sub(r"\s+", " ", str(c)).strip() or None) if c is not None else None for c in r] for r in rows]
    return [r for r in out if any(r)]


def _covers_figure(rows: List[List[Any]]) -> bool:
    return any(strict_concept(next((str(c) for c in r[:3] if c and re.search(r"[A-Za-z]{2}", str(c))), "")) for r in rows)


def read_pdf(data: bytes, progress: Callable[[str, float], None] = lambda stage, share: None) -> Dict[str, Any]:
    """{'company', 'document_type', 'filing_date', 'pages': [text], 'tables': [{'page', 'kind', 'rows'}]}"""
    import pymupdf

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        raise UnreadableFiling("This file couldn't be opened as a PDF. It may be damaged or only partly downloaded.")
    if doc.needs_pass:
        raise UnreadableFiling("This PDF is password protected. Upload a copy without a password.")
    if doc.page_count > MAX_PAGES:
        raise UnreadableFiling(f"This PDF has {doc.page_count:,} pages. The limit is {MAX_PAGES:,}.")
    texts = []
    for i, page in enumerate(doc):
        texts.append(page.get_text())
        if i % 20 == 0:
            progress("text", i / doc.page_count)
    check_readable(texts)

    tables: List[Dict[str, Any]] = []
    wanted = [i for i, t in enumerate(texts) if has_headline_figure(t)]
    litigation = next((i for i, t in enumerate(texts) if i >= 10 and has_litigation_table(t)), None)
    if litigation is not None:
        wanted = sorted(set(wanted) | {litigation, min(litigation + 1, len(texts) - 1)})
    covered = set()
    for n, i in enumerate(wanted):
        progress("tables", n / len(wanted))
        for found in doc[i].find_tables().tables:
            rows = _clean(found.extract())
            if rows:
                tables.append({"page": i + 1, "kind": "t", "rows": rows})
                if _covers_figure(rows):
                    covered.add(i)
    # Borderless tables have no ruled lines to find, so rebuild those from the text
    for i, text in enumerate(texts):
        if i not in covered:
            tables += [{"page": i + 1, "kind": "tx", "rows": _clean(rows)} for rows in extract_text_tables(text)]
    progress("tables", 1.0)
    return {"company": next(filter(None, map(detect_company, texts[:3])), ""), "document_type": detect_type(texts),
            "filing_date": detect_date(texts), "pages": texts, "tables": tables}


# --------------------------------------------------
# Building searchable records (server)
# --------------------------------------------------

def company_key(company: str) -> str:
    """The same company must get the same key for its draft and final, so the two can be compared."""
    s = re.sub(r"\b(limited|ltd|private|pvt|the)\b", " ", company.lower())
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")[:32].strip("_")
    if not s:
        raise UnreadableFiling("Enter the company's name.")
    return s if s[0].isalpha() else f"co_{s}"


def split_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Overlapping pieces that end on a line or word where possible."""
    text, out, start = text.strip(), [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start + size // 2, end), text.rfind(". ", start + size // 2, end))
            cut = cut if cut > 0 else text.rfind(" ", start + size // 2, end)
            end = cut + 1 if cut > 0 else end
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
        space = text.find(" ", start, end)
        start = space + 1 if space > 0 else start
    return [c for c in out if c]


def build_records(filing: Dict[str, Any], is_latest: bool) -> Dict[str, List[Dict[str, Any]]]:
    """{'pages', 'tables', 'text_chunks'} in the same shape as data/processed."""
    key, doc_type = company_key(filing["company"]), filing["document_type"]
    prefix = f"{key}_{doc_type.lower()}"
    base = {"company": filing["company"], "ipo_id": key, "document_type": doc_type,
            "filing_date": filing.get("filing_date"), "is_latest": is_latest}
    pages = [{**base, "page": i, "content_type": "text", "text": t} for i, t in enumerate(filing["pages"], 1)]
    sections = build_document_section_hierarchy(pages)
    chunks = [{**base, "chunk_id": f"{prefix}_p{p['page']}_c{n}", "page": p["page"], "content_type": "text",
               **sections.get(p["page"], {}), "text": piece}
              for p in pages for n, piece in enumerate(split_text(p["text"]), 1)]
    tables, seen = [], {}
    for t in find_statements(filing["pages"]) + tables_from_text(filing["pages"], filing["tables"]) + filing["tables"] + tables_without_rows(filing["pages"], filing["tables"]):
        where = (t["page"], t["kind"])
        seen[where] = seen.get(where, 0) + 1
        tables.append({**base, "table_id": f"{prefix}_p{t['page']}_{t['kind']}{seen[where]}", "page": t["page"],
                       "content_type": "table", "rows": t["rows"]})
    return {"pages": pages, "tables": tables, "text_chunks": chunks}
