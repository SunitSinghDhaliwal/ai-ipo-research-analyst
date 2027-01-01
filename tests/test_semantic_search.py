"""Semantic search once failed silently on every scoped question, leaving keyword search only."""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")
for sub in ("src/retrieval", "src/utils"):
    sys.path.insert(0, str(ROOT / sub))

import hybrid_retriever as h


class TestSemanticSearch(unittest.TestCase):
    def test_every_company_returns_results_with_real_filters(self):
        for ipo in {d["metadata"]["ipo_id"] for d in h.documents}:
            f = h.chroma_filter({"ipo_id": ipo, "is_latest": True, "content_type": "table"})
            hits = h.vector_store.similarity_search("revenue and profit", k=5, filter=f)
            self.assertEqual(len(hits), 5, ipo)
            self.assertEqual({x.metadata["ipo_id"] for x in hits}, {ipo})

    def test_index_covers_every_document(self):
        self.assertTrue(all(v["ok"] for v in h.index_health().values()), h.index_health())


if __name__ == "__main__":
    unittest.main()
