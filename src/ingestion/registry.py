"""
Filing housekeeping: safe names for uploads, collision-free source IDs, and
keeping exactly one filing per company marked as the latest.
"""
import json
import re
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
# Companies indexed before prefixes used the full ID. Their existing citations must keep working.
_LEGACY_PREFIX = {"hdbfs_ipo": "hdbfs", "jio_platforms_ipo": "jio"}
_FILES = ("text_chunks.json", "tables.json", "pages.json")


def clean_ipo_id(raw: str) -> str:
    """Lowercase letters, digits and underscores only, so it is safe as a folder name."""
    s = re.sub(r"[^a-z0-9]+", "_", (raw or "").lower()).strip("_")
    if not s or len(s) > 64:
        raise ValueError("IPO identifier must contain 1 to 64 letters or digits.")
    return s


def source_prefix(ipo_id: str, doc_type: str) -> str:
    """Unique per company: tata_motors_ipo and tata_capital_ipo must not share IDs."""
    base = _LEGACY_PREFIX.get(ipo_id) or re.sub(r"_ipo$", "", ipo_id)
    return f"{base}_{doc_type.lower()}"


def _first(path: Path) -> dict:
    try:
        return (json.loads(path.read_text(encoding="utf-8")) or [{}])[0]
    except (OSError, ValueError):
        return {}


def demote_older_filings(ipo_id: str, keep: Path, vector_store=None, processed_dir: Optional[Path] = None) -> List[str]:
    """Mark every other filing of this company as not latest, on disk and in the vector index."""
    changed = []
    for d in sorted((processed_dir or PROCESSED_DIR).iterdir()):
        if not d.is_dir() or d.resolve() == keep.resolve() or _first(d / "text_chunks.json").get("ipo_id") != ipo_id:
            continue
        ids = []
        for name in _FILES:
            f = d / name
            if not f.exists():
                continue
            records = json.loads(f.read_text(encoding="utf-8"))
            if not any(r.get("is_latest", True) for r in records):
                continue
            for r in records:
                r["is_latest"] = False
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(f)
            ids += [r.get("chunk_id") or r.get("table_id") for r in records if r.get("chunk_id") or r.get("table_id")]
        if ids:
            changed.append(d.name)
        if ids and vector_store is not None:
            col = vector_store._collection
            for i in range(0, len(ids), 500):
                got = col.get(ids=ids[i:i + 500], include=["metadatas"])
                if got["ids"]:
                    col.update(ids=got["ids"], metadatas=[{**m, "is_latest": False} for m in got["metadatas"]])
    return changed
