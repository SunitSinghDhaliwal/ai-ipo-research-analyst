import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "ingestion"))

from registry import clean_ipo_id, demote_older_filings, source_prefix


class TestRegistry(unittest.TestCase):
    def test_ids_cannot_leave_the_data_folder(self):
        self.assertEqual(clean_ipo_id("../../etc/passwd"), "etc_passwd")
        with self.assertRaises(ValueError):
            clean_ipo_id("../..")

    def test_same_first_word_does_not_collide(self):
        self.assertNotEqual(source_prefix("tata_motors_ipo", "DRHP"), source_prefix("tata_capital_ipo", "DRHP"))
        self.assertEqual(source_prefix("hdbfs_ipo", "RHP"), "hdbfs_rhp")

    def test_new_filing_retires_the_old_one_only_for_that_company(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for d, ipo in (("a_drhp", "a"), ("a_rhp", "a"), ("b_drhp", "b")):
                (root / d).mkdir()
                (root / d / "text_chunks.json").write_text(json.dumps([{"chunk_id": d, "ipo_id": ipo, "is_latest": True}]))
            self.assertEqual(demote_older_filings("a", root / "a_rhp", processed_dir=root), ["a_drhp"])
            latest = lambda d: json.loads((root / d / "text_chunks.json").read_text())[0]["is_latest"]
            self.assertEqual([latest(d) for d in ("a_drhp", "a_rhp", "b_drhp")], [False, True, True])


if __name__ == "__main__":
    unittest.main()
