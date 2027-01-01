"""Right numbers in the wrong place, false warnings, and the last layouts the reader missed."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

from ipo_core.figures import annual_figures
from ipo_core.litigation import TOTAL_LABEL, find_summary, read_summary, summary_text, tables_from_text
from ipo_core.statements import tables_without_rows
from ipo_core.verify import material_numbers, verify_answer

CITE = " [x_rhp_p56_t1, Page 56]"


def issues(answer, text="", reported=None, calc=None, extra=()):
    sources = [{"source_id": "x_rhp_p56_t1", "page": 56, "text": text}, *extra]
    return [i["type"] for i in verify_answer(answer, sources, calc, None, reported)["issues"]]


class LitigationTotals(unittest.TestCase):
    TEXT = f"- Against our Company: Tax: 4; Material civil: 1. {TOTAL_LABEL} 36.62 (₹ million)"

    def test_total_beside_one_kind_is_flagged(self):
        self.assertEqual(issues("| | Material civil litigation | 1 | 36.62 |" + CITE, self.TEXT), ["total_as_one_kind"])

    def test_total_for_the_party_is_fine(self):
        self.assertEqual(issues("| Against the Company | 4 tax, 1 material civil | 36.62 |" + CITE, self.TEXT), [])
        self.assertEqual(issues("- Total for all tax and other cases: ₹36.62 million" + CITE, self.TEXT), [])

    def test_an_amount_for_a_single_kind_is_not_called_a_total(self):
        rows = [["Name", "Criminal", "Tax", "Statutory", "Aggregate amount (₹ million)"], ["Against our Directors", "Nil", "8", "Nil", "8.31"],
                ["Against our Company", "2", "6", "Nil", "9.50"]]
        text = summary_text(read_summary(rows)).split("\n")
        self.assertIn("Amount: 8.31", text[0])
        self.assertIn(TOTAL_LABEL + " 9.50", text[1])


class LitigationTable(unittest.TestCase):
    ROWS = [["Name", "Criminal", "Tax", "Statutory", "Aggregate amount (₹ million)"], ["Against our Company", "34(1)", "6", "Nil", "9.50"],
            ["Against our Directors", "Nil", "1", "Nil", "8.31"], ["By our Company", "Nil", "Nil", "Nil", "Nil"]]

    def test_one_row_per_party_with_its_own_page(self):
        text = find_summary([{"table_id": "x_rhp_p56_t1", "page": 56, "rows": self.ROWS}])["markdown"]
        self.assertIn("| Against our Company | 34 criminal, 6 tax | 9.50 in total | [x_rhp_p56_t1, Page 56] |", text)
        self.assertIn("| Against our Directors | 1 tax | 8.31 | [x_rhp_p56_t1, Page 56] |", text)
        self.assertIn("Nil or not applicable: By our Company", text)


class DeniedCases(unittest.TestCase):
    TABLE = ("| Party | Open cases | Amount | Source |\n|---|---|---|---|\n| Against our Company | 3 tax, 1 material civil | 8.38 in total | [x_rhp_p56_t1, Page 56] |\n"
             "| By our Company | 34 criminal | 196.00 | [x_rhp_p56_t1, Page 56] |\n\n")

    def check(self, line):
        return [t for t in issues(self.TABLE + line, "3 1 8.38 34 196.00") if t == "contradicts_table"]

    def test_saying_none_when_the_table_lists_some(self):
        for line in ("There are **zero tax cases** against X Limited.", "- No criminal, tax or regulatory proceedings against the Company.", "No criminal cases were filed by the Company."):
            self.assertEqual(self.check(line), ["contradicts_table"], line)

    def test_true_statements_pass(self):
        for line in ("No outstanding material tax proceedings against the Company.", "There are no criminal proceedings against the Company.",
                     "No tax cases against our Directors.", "There are 3 tax cases against the Company.", "No tax proceedings by or against our Promoters.",
                     "1 material civil case (no amount specified), and 3 tax and 1 civil case against the Company."):
            self.assertEqual(self.check(line), [], line)


class LitigationFromText(unittest.TestCase):
    HEAD = [["Name", "Criminal Proceedings", "Tax Proceedings", "Statutory Proceedings", "Aggregate amount (₹ million)"]]
    TEXT = ("Name\nCriminal Proceedings\nTax Proceedings\nStatutory Proceedings\nAggregate amount\nCompany\nAgainst our \nCompany \n8 \n9 \nNot \nApplicable \n82.28 \n"
            "Promoters\nBy our \nPromoters\n3\n1\nNil\n")

    def test_rows_lost_by_the_table_finder(self):
        pages = [""] * 11 + [self.TEXT]
        out = tables_from_text(pages, [{"page": 12, "kind": "t", "rows": self.HEAD}])
        text = find_summary([{**t, "table_id": "x"} for t in out])["text"]
        self.assertIn("Against our Company: Criminal Proceedings: 8; Tax Proceedings: 9", text)
        self.assertNotIn("Promoters", text)  # one value short, so its columns aren't certain

    def test_a_table_that_reads_cleanly_is_left_alone(self):
        rows = self.HEAD + [["Against our Company", "8", "9", "Nil", "82.28"]]
        self.assertEqual(tables_from_text([""] * 11 + [self.TEXT], [{"page": 12, "kind": "t", "rows": rows}]), [])


class WrongMetric(unittest.TestCase):
    FACTS = {"net_worth": [5369.08, 4350.48], "pat": [94.12, 521.27]}

    def test_a_different_figure_under_a_metric_name(self):
        src = "67.92 1,993.07 94.12 521.27 427.15"
        self.assertEqual(issues("- FY 2026 PAT: **₹67.92 million**" + CITE, src, self.FACTS), ["wrong_metric"])
        self.assertEqual(issues("| Net worth | 1,993.07 |" + CITE, src, self.FACTS), ["wrong_metric"])
        self.assertEqual(issues("| Fiscal | Net loss (₹ million) |\n|---|---|\n| FY2026 | 67.92 |" + CITE, src, self.FACTS), ["wrong_metric"])

    def test_right_figures_changes_and_longer_labels_pass(self):
        src = "94.12 521.27 427.15 1,993.07"
        for line in ("- FY 2026 PAT: ₹94.12 million", "| Metric | FY2025 | FY2026 | Change |\n|---|---|---|---|\n| PAT | 521.27 | 94.12 | 427.15 |" ,
                     "- Net worth of Razorpay Payments: 1,993.07", "- PAT: improved by an increase of 427.15"):
            self.assertEqual(issues(line + CITE, src, self.FACTS), [], line)


class FalseWarnings(unittest.TestCase):
    def test_statutes_are_not_amounts(self):
        self.assertEqual(material_numbers("Cases under Section 138 of the Negotiable Instruments Act, 1881 and Sections 420, 406 and 120(B)"), [])
        self.assertEqual(material_numbers("Section 138 cases involve ₹196.00 million"), ["196.00"])

    def test_a_table_running_on_to_the_next_page(self):
        nxt = lambda page: {"source_id": f"x_rhp_p{page}_c1", "page": page, "text": "1,787.35"}
        self.assertEqual(issues("Capital expenditure: 1,787.35" + CITE, "", extra=[nxt(57)]), [])
        self.assertEqual(issues("Capital expenditure: 1,787.35" + CITE, "", extra=[nxt(60)]), ["misattributed_number"])


class Layouts(unittest.TestCase):
    def figures(self, rows):
        return {c: {p: f["value"] for p, f in per.items()} for c, per in annual_figures([{"table_id": "x_t1", "page": 1, "rows": rows}], "₹ million").items()}

    def test_total_assets_printed_only_as_a_sum(self):
        rows = [["Particulars", "Fiscal 2026", "Fiscal 2025"], ["Total Non - Current Assets (A)", "60.5", "40.0"], ["Total Current Assets (B)", "9.5", "10.0"]]
        self.assertEqual(self.figures(rows + [["Total (C = A+B)", "70.0", "50.0"]]), {"total_assets": {"FY2026": 70.0, "FY2025": 50.0}})
        self.assertEqual(self.figures(rows + [["Total (C = A+B)", "71.0", "50.0"]]), {})

    def test_reported_columns_survive_beside_pro_forma_ones(self):
        rows = [["Particulars", "Restated Consolidated", None, "Proforma Combined", None], [None, "Fiscal 2026", "Fiscal 2025", "Fiscal 2026", "Fiscal 2025"],
                ["Net worth", "31,630.61", "1,171.23", "40,867.59", "27,452.84"]]
        self.assertEqual(self.figures(rows), {"net_worth": {"FY2026": 31630.61, "FY2025": 1171.23}})

    def test_total_income_beats_total_revenue(self):
        head = ["Particulars", "Fiscal 2026"]
        self.assertEqual(self.figures([head, ["Total revenue", "25.5"], ["Total income", "29.5"]]), {"total_income": {"FY2026": 29.5}})
        self.assertEqual(self.figures([head, ["Total revenue", "25.5"]]), {"total_income": {"FY2026": 25.5}})

    def test_rows_without_ruled_lines(self):
        page = "Our results are below.\nKPI \nUnit \nFor the six months ended September 30, \n2026 \nFiscal \n2026 \n2025 \nNet Worth[6] \n₹ million \n21,231.85 \n18,733.87 \n20,146.75 \n"
        out = tables_without_rows([page], [{"page": 1, "kind": "t", "rows": [["KPI", "Unit", "Fiscal"], [None, None, "2026"]]}])
        self.assertEqual(out[0]["rows"], [["Particulars", "September 2026", "Fiscal 2026", "Fiscal 2025"], ["Net Worth[6]", "21,231.85", "18,733.87", "20,146.75"]])

    def test_a_rebuilt_table_that_disagrees_with_itself_is_dropped(self):
        page = "Particulars \nFiscal 2026 \nFiscal 2025 \nTotal Assets \n5,656.1 \n5,231.2 \nTotal Assets \n65.8 \n50.2 \n"
        self.assertEqual(tables_without_rows([page], [{"page": 1, "kind": "t", "rows": [["Particulars", "Fiscal 2026", "Fiscal 2025"]]}]), [])


if __name__ == "__main__":
    unittest.main()
