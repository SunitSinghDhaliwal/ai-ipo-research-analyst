"""Questions about sections every prospectus must carry, and part-year figures passed off as full years."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

import index
from ipo_core.facts import compute, prompt_block
from ipo_core.litigation import find_summary, has_litigation_table, read_summary, summary_text
from ipo_core.verify import verify_answer
from uploads import Corpus

HEAD = [["Name of", "Number of", "Number of Tax Proceedings", "Statutory or Regulatory", "Aggregate"], ["Entity", "Criminal Proceedings", None, None, "amount (in ₹ million)*"]]


class TestLitigationSummary(unittest.TestCase):
    def test_counts_keep_their_column(self):
        rows = HEAD + [["Company", None, None, None, None], ["Against our Company", "Nil", "3", "1", "8.38"], ["By our Company", "2*#", "NA", "N/A", "-"]]
        [against, by] = read_summary(rows)
        self.assertEqual(against["counts"], {"Number of Criminal Proceedings": "Nil", "Number of Tax Proceedings": "3", "Statutory or Regulatory": "1", "Aggregate amount (in ₹ million)*": "8.38"})
        self.assertEqual(by["counts"]["Number of Criminal Proceedings"], "2*#")
        self.assertIn("Number of Tax Proceedings: 3", summary_text([against]))
        self.assertIn("Nil: Number of Criminal Proceedings", summary_text([against]))

    def test_incomplete_row_is_not_reported_in_part(self):
        rows = HEAD + [["By our Company", "1", "2", "3", "4.0"], ["Against our Company", None, "13", "N.A.", "3,081.28"]]
        text = summary_text(read_summary(rows))
        self.assertIn("Against our Company: not readable", text)
        self.assertNotIn("3,081.28", text)

    def test_merged_cells_and_other_tables_are_refused(self):
        self.assertEqual(read_summary([HEAD[0], ["", "Criminal proceedings 5 Nil", "Tax N/A 3", "Nil", "9"], ["x", "1", "2", "3", "4"]]), [])
        self.assertEqual(read_summary([["Particulars", "Fiscal 2026", "Fiscal 2025", "Fiscal 2024"], ["Revenue", "1,000", "900", "800"]]), [])
        self.assertIsNone(find_summary([]))


class TestRequiredSections(unittest.TestCase):
    def corpus(self, pages, tables=()):
        base = {"ipo_id": "acme", "document_type": "RHP", "is_latest": True}
        return Corpus(None, [{**base, "chunk_id": f"acme_rhp_p{p}_c1", "page": p, "text": t} for p, t in pages], [{**base, **t} for t in tables], {"acme": "Acme"})

    def test_use_of_proceeds_goes_to_the_section(self):
        c = self.corpus([(3, "OBJECTS OF THE OFFER 120"), (50, "see OBJECTS " + "x " * 200 + "OBJECTS OF THE OFFER"), (120, "118 OBJECTS OF THE OFFER The Net Proceeds will repay loans"), (121, "more")])
        got = index.required_section_chunks("What will the company use the IPO proceeds for?", "acme", "latest", c)
        self.assertEqual([x["page"] for x in got], [120, 121])
        self.assertEqual(index.required_section_chunks("What was revenue?", "acme", "latest", c), [])

    def test_litigation_question_gets_named_counts(self):
        page = "Name Criminal proceedings Tax proceedings Statutory or regulatory actions Against our Company Nil 3 1 8.38"
        self.assertTrue(has_litigation_table(page))
        t = {"chunk_id": "acme_rhp_p30_t1", "page": 30, "rows": HEAD + [["Against our Company", "Nil", "3", "1", "8.38"]], "text": "x"}
        got = index.required_section_chunks("What litigation is disclosed?", "acme", "latest", self.corpus([(30, page)], [t]))
        self.assertEqual(got[0]["chunk_id"], "acme_rhp_p30_t1")
        self.assertIn("Number of Tax Proceedings: 3", got[0]["text"])


class TestPartYears(unittest.TestCase):
    part = [{"metric": "Revenue from operations", "period": "Jun 2026", "value": 11817.81}]
    src = [{"source_id": "a_rhp_p1_st1", "page": 1, "text": "Revenue 11,817.81 21,943.26"}]

    def issues(self, text):
        return [i["type"] for i in verify_answer(text, self.src, None, self.part)["issues"]]

    def test_quarter_presented_as_a_year_is_flagged(self):
        self.assertEqual(self.issues("FY2026 revenue was ₹11,817.81 million [a_rhp_p1_st1, Page 1]"), ["part_year"])
        self.assertEqual(self.issues("Revenue for the quarter to June 2026 (FY2027) was ₹11,817.81 million [a_rhp_p1_st1, Page 1]"), [])
        self.assertEqual(self.issues("FY2026 revenue was ₹21,943.26 million [a_rhp_p1_st1, Page 1]"), [])

    def test_full_year_figures_are_supplied_when_a_year_is_missing(self):
        facts = {"revenue": {"FY2026": {"value": 21943.26, "unit": "₹ million", "source_id": "a_rhp_p1_st1", "page": 1}}}
        text = prompt_block(compute("What was revenue growth from FY2026 to FY2027?", facts))
        self.assertIn("FY2026: 21,943.26 ₹ million [a_rhp_p1_st1, Page 1]", text)
        self.assertIn("NOT REPORTED IN THIS FILING: Revenue from operations for FY2027", text)


if __name__ == "__main__":
    unittest.main()
