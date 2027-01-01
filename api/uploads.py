"""
A visitor's own filings, for the length of one request.

The browser sends page text and tables (gzip JSON, about 0.7 MB per filing).
They are written to a temporary folder in the same layout as the bundled
filings, so every other module works on them unchanged, and then deleted.
"""
import json
import shutil
import tempfile
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ipo_core import facts, filing_diff
from ipo_core.reader import MAX_PAGES, UnreadableFiling, build_records, company_key

MAX_SENT = 4_400_000  # Vercel refuses request bodies over 4.5 MB
MAX_UNPACKED = 40_000_000
MAX_TABLES = 3000
_CORE = Path(__file__).resolve().parent / "ipo_core"


class UploadProblem(ValueError):
    """The message is shown to the visitor as it is."""


class Corpus:
    def __init__(self, processed_dir: Optional[Path], chunks: List[Dict[str, Any]], tables: List[Dict[str, Any]], names: Dict[str, str]):
        self.processed_dir, self.chunks, self.tables, self.names = processed_dir, chunks, tables, names
        self.bm25: Dict[Any, Any] = {}
        self._filed: Dict[str, set] = {}
        for c in chunks:
            self._filed.setdefault(c.get("ipo_id"), set()).add((c.get("document_type") or "").upper())

    def filed(self, ipo_id: str) -> set:
        return self._filed.get(ipo_id, set())

    def only_company(self) -> str:
        return next(iter(self.names))


def reader_sources() -> Dict[str, str]:
    return {f"ipo_core/{f.name}": f.read_text(encoding="utf-8") for f in sorted(_CORE.glob("*.py"))}


def _unpack(raw: bytes) -> Dict[str, Any]:
    if len(raw) > MAX_SENT:
        raise UploadProblem("These filings are too large to send together. Try one filing at a time.")
    unzip = zlib.decompressobj(wbits=31)
    try:
        data = unzip.decompress(raw, MAX_UNPACKED)
        if unzip.unconsumed_tail:
            raise UploadProblem("This filing holds more text than the app can handle.")
        body = json.loads(data)
    except (zlib.error, UnicodeDecodeError, json.JSONDecodeError):
        raise UploadProblem("The filing didn't arrive intact. Please try again.")
    if not isinstance(body, dict):
        raise UploadProblem("The filing didn't arrive intact. Please try again.")
    return body


def _clean_filing(f: Any) -> Dict[str, Any]:
    """Keep only the expected fields and types: this comes from outside."""
    bad = UploadProblem("The filing didn't arrive intact. Please read the PDF again.")
    if not isinstance(f, dict) or f.get("document_type") not in ("DRHP", "RHP"):
        raise bad
    pages, tables = f.get("pages"), f.get("tables")
    if not isinstance(pages, list) or not 0 < len(pages) <= MAX_PAGES or not all(isinstance(p, str) for p in pages):
        raise bad
    if not isinstance(tables, list) or len(tables) > MAX_TABLES:
        raise bad
    clean = []
    for t in tables:
        if not (isinstance(t, dict) and isinstance(t.get("page"), int) and 0 < t["page"] <= len(pages)
                and t.get("kind") in ("t", "tx") and isinstance(t.get("rows"), list) and all(isinstance(r, list) for r in t["rows"])):
            raise bad
        clean.append({"page": t["page"], "kind": t["kind"],
                      "rows": [[None if c is None else str(c) for c in r] for r in t["rows"]]})
    date = f.get("filing_date")
    return {"company": " ".join(str(f.get("company") or "").split())[:120], "document_type": f["document_type"],
            "filing_date": date if isinstance(date, str) and len(date) == 10 else None, "pages": pages, "tables": clean}


@contextmanager
def open_corpus(raw: bytes, searchable_tables: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]]):
    body = _unpack(raw)
    sent = body.get("filings")
    if not isinstance(sent, list) or not 1 <= len(sent) <= 2:
        raise UploadProblem("Send one filing, or the DRHP and RHP of one company.")
    filings = [_clean_filing(f) for f in sent]
    try:
        keys = {company_key(f["company"]) for f in filings}
    except UnreadableFiling as e:
        raise UploadProblem(str(e))
    types = {f["document_type"] for f in filings}
    if len(keys) != 1 or len(types) != len(filings):
        raise UploadProblem("Send one filing, or the DRHP and RHP of one company.")
    folder = Path(tempfile.mkdtemp(prefix="filing_"))
    try:
        chunks, tables = [], []
        for f in filings:
            records = build_records(f, is_latest=f["document_type"] == ("RHP" if "RHP" in types else "DRHP"))
            out = folder / f["document_type"].lower()
            out.mkdir()
            for name, rows in records.items():
                (out / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            chunks += records["text_chunks"]
            tables += records["tables"]
        yield body, Corpus(folder, chunks, searchable_tables(tables), {keys.pop(): filings[-1]["company"]})
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        facts._filing_facts.cache_clear()  # don't keep a visitor's figures in memory either
        filing_diff._compare.cache_clear()
