"""The code that runs in a visitor's browser. Standard library only, except the real-PDF test."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))

from ipo_core.figures import annual_figures, filing_unit
from ipo_core.reader import (UnreadableFiling, build_records, check_readable, company_key, detect_company,
                             detect_date, detect_type, read_pdf, split_text)

PDFS = {"hdbfs_ipo": ("hdb_financial_services/rhp/hdb_financial_services_rhp.pdf", "HDB Financial Services Limited", "RHP", "2025-06-19"),
        "moel_ipo": ("maharashtra_oil_extractions_drhp.pdf", "Maharashtra Oil Extractions Limited", "DRHP", "2026-09-13"),
        "jio_platforms_ipo": ("jio_platforms_ipo/drhp/jio_platforms_drhp.pdf", "JIO Platforms Limited", "DRHP", "2026-06-19")}


class TestDetection(unittest.TestCase):
    def test_final_prospectus_that_mentions_its_draft(self):
        text = "this Red Herring Prospectus " * 5 + "this Draft Red Herring Prospectus"
        self.assertEqual(detect_type([text]), "RHP")
        self.assertEqual(detect_type(["this Draft Red\nHerring Prospectus " * 4]), "DRHP")
        self.assertIsNone(detect_type(["Annual report of the company"]))

    def test_company_comes_from_above_the_cin(self):
        cover = "KFIN SHARE LIMITED\nOUR PROMOTER\nACME RENEWABLES AND POWER \nSYSTEMS LIMITED \nCorporate Identity Number: U123\nHDFC BANK LIMITED"
        self.assertEqual(detect_company(cover), "Acme Renewables And Power Systems Limited")

    def test_date(self):
        self.assertEqual(detect_date(["RED HERRING PROSPECTUS\nDated: June 9, 2025\n"]), "2025-06-09")
        self.assertIsNone(detect_date(["no date"]))

    def test_unusable_pdfs_are_explained(self):
        for pages, word in ((["", " "] * 100, "scanned"), (["An annual report. " * 50] * 100, "DRHP or RHP"), (["x" * 999] * 1501, "1,501")):
            with self.assertRaises(UnreadableFiling) as e:
                check_readable(pages)
            self.assertIn(word, str(e.exception))

    def test_draft_and_final_share_a_key(self):
        self.assertEqual(company_key("Acme Foods Limited"), company_key("ACME FOODS LTD."))
        self.assertEqual(company_key("3B Films Limited"), "co_3b_films")
        with self.assertRaises(UnreadableFiling):
            company_key("Limited")


class TestRecords(unittest.TestCase):
    def test_split_keeps_every_word(self):
        words = [f"w{i}" for i in range(2000)]
        pieces = split_text(" ".join(words))
        self.assertEqual({w for p in pieces for w in p.split()}, set(words))
        self.assertLessEqual(max(map(len, pieces)), 1000)
        self.assertEqual(split_text("x" * 2500)[0], "x" * 1000)  # no spaces to cut at

    def test_ids_are_citable_and_unique(self):
        t = {"page": 1, "kind": "t", "rows": [["Revenue from operations", "1"]]}
        r = build_records({"company": "Acme Limited", "document_type": "DRHP", "pages": ["hello " * 400], "tables": [t, t, {**t, "kind": "tx"}]}, True)
        self.assertEqual([x["table_id"] for x in r["tables"]], ["acme_drhp_p1_t1", "acme_drhp_p1_t2", "acme_drhp_p1_tx1"])
        self.assertEqual(r["text_chunks"][0]["chunk_id"], "acme_drhp_p1_c1")


class TestRealFilings(unittest.TestCase):
    def check(self, ipo):
        path, company, doc_type, date = PDFS[ipo]
        pdf = ROOT / "data" / "raw" / path
        if not pdf.exists():
            self.skipTest("The PDFs are not in git")
        f = read_pdf(pdf.read_bytes())
        self.assertEqual((f["company"], f["document_type"], f["filing_date"]), (company, doc_type, date))
        got = annual_figures(build_records(f, True)["tables"], filing_unit(f["pages"]))
        gold = json.loads((ROOT / "evals" / "golden.json").read_text(encoding="utf-8"))["figures"][ipo]
        pairs = [(v, got.get(c, {}).get(y, {}).get("value")) for c, ys in gold.items() for y, v in ys.items() if y != "page"]
        self.assertEqual([p for p in pairs if p[1] not in (None, p[0])], [], "a wrong figure is worse than a missing one")
        self.assertGreaterEqual(sum(a == b for a, b in pairs), len(pairs) - 1)

    def test_hdb(self):
        self.check("hdbfs_ipo")

    def test_maharashtra_oil(self):
        self.check("moel_ipo")

    def test_jio(self):
        self.check("jio_platforms_ipo")


if __name__ == "__main__":
    unittest.main()
