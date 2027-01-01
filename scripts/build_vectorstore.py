"""
Automated Chroma Vector Store Builder.
Indexes every filing in data/processed/ into Chroma. Skips what is already indexed, so it can resume.
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ingest_ipo import run_pipeline



def discover_filings():
    """Every processed filing, so a newly added company can never be left out of the index."""
    for d in sorted((PROJECT_ROOT / "data" / "processed").iterdir()):
        chunks = d / "text_chunks.json"
        if chunks.exists():
            first = json.loads(chunks.read_text(encoding="utf-8"))[0]
            yield {
                "company": first["company"], "ipo_id": first["ipo_id"], "doc_type": first["document_type"],
                "version": first["document_version"], "filing_date": first["filing_date"],
                "is_latest": first["is_latest"], "processed_dir": str(d),
            }


def main():
    print("=" * 80)
    print("BUILDING CHROMA VECTOR STORE FROM PROCESSED IPO FILINGS")
    print("=" * 80)

    for item in discover_filings():
        p_dir = Path(item["processed_dir"])
        if not p_dir.exists():
            print(f"Skipping {item['company']} ({item['doc_type']}): directory {p_dir} not found.")
            continue

        print(f"\n--> Indexing: {item['company']} ({item['doc_type']}) from {p_dir.name}...")
        run_pipeline(
            pdf_path=None,
            company=item["company"],
            ipo_id=item["ipo_id"],
            doc_type=item["doc_type"],
            version=item["version"],
            filing_date=item["filing_date"],
            is_latest=item["is_latest"],
            processed_dir=item["processed_dir"],
            index_only=True,
            only_missing=True
        )

    print("\n" + "=" * 80)
    print("ALL PROCESSED IPO DOCUMENTS SUCCESSFULLY INDEXED INTO CHROMA!")
    print("=" * 80)

if __name__ == "__main__":
    main()
