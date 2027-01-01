"""Layouts that broke on the second set of ten new filings."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

from ipo_core.facts import compute, concepts_in_query, prompt_block
from ipo_core.figures import annual_figures, column_periods, row_values, strict_concept
from ipo_core.filing_diff import extract_risk_factors
from ipo_core.litigation import read_summary
from ipo_core.reader import detect_company
from ipo_core.statements import find_statements


def table(tid, rows):
    return {"table_id": tid, "page": 1, "rows": rows}


class Labels(unittest.TestCase):
    def test_row_references_are_ignored(self):
        for label, concept in {
            "III. Total Income (I+II)": "total_income", "Total Assets (A+B)": "total_assets", "Total assets (A)+(B)": "total_assets",
            "Net Worth (D=A+B+C) (in ₹ million)": "net_worth", "Net worth(3), as restated (C)": "net_worth",
            "Profit before tax (E)=(C)+(D)": "pbt", "Profit/(Loss) for the period/year (I=G+H)": "pat",
            "Total Assets and Regulatory Deferral Account Debit Balances": "total_assets",
        }.items():
            self.assertEqual(strict_concept(label), concept, label)

    def test_similar_labels_still_do_not_count(self):
        for label in ("Total Equity and Liabilities (A+B+C)", "Return on Net Worth (%) (E/D)", "Total comprehensive income (I)=(G)+(H)",
                      "Profit before share of profit of an associate and tax (C)=(A)-(B)", "Total (C = A+B)"):
            self.assertIsNone(strict_concept(label), label)


class Columns(unittest.TestCase):
    def test_a_dash_holds_its_place(self):
        periods = {1: "Sep 2026", 2: "FY2026", 3: "FY2025", 4: "FY2024"}
        self.assertEqual(row_values(["Revenue", "3,935.93", "1,726.41", "-", "-"], periods), {"Sep 2026": 3935.93, "FY2026": 1726.41})

    def test_the_end_of_a_date_is_not_an_amount(self):
        periods, _ = column_periods([["Particulars", "As at", "As at March"], [None, "September 30,", "31, 2025"], [None, "2026", None], ["Net Worth", "5.0", "4.0"]])
        self.assertEqual(periods, {1: "Sep 2026", 2: "FY2025"})


class Statements(unittest.TestCase):
    def test_total_comprehensive_loss_is_not_profit_after_tax(self):
        page = """SUMMARY OF THE RESTATED CONSOLIDATED STATEMENT OF PROFIT AND LOSS
Particulars\nMarch 31,\n2026\nMarch 31,\n2025
Revenue from operations\n2,465.83\n1,979.32
Total income (I)\n2,653.94\n2,184.53
V. Restated profit/(loss) for the\nperiod / year (III-IV)\n(94.12)\n(521.27)
VII. Restated Total comprehensive\nprofit/(loss) for the period / year\n(V+VI)\n(67.92)\n(524.91)"""
        rows = find_statements([page])[0]["rows"]
        self.assertEqual([r[1:] for r in rows if strict_concept(r[0]) == "pat"], [["(94.12)", "(521.27)"]])

    def test_a_month_split_across_lines_and_day_first_dates(self):
        page = """Summary of restated consolidated statement of profit and loss
Particulars\nMarc\nh 31,\n2026\n31st March 2025
Revenue from operations\n5,000.10\n4,000.20\nTotal income\n5,100.10\n4,100.20"""
        self.assertEqual(find_statements([page])[0]["rows"][0], ["Particulars", "March 2026", "March 2025"])


class WrongEntity(unittest.TestCase):
    STATED = table("x_st1", [["Particulars", "Fiscal 2026", "Fiscal 2025"], ["Total equity", "20,185.93", "23,885.24"]])

    def test_pro_forma_tables_are_ignored(self):
        t = table("x_t1", [["Particulars", "Proforma Special Purpose Carved-Out Combined basis", None], [None, "Fiscal 2026", "Fiscal 2025"],
                           ["Revenue from operations", "7,297.81", "7,075.20"]])
        self.assertEqual(annual_figures([t], "₹ million"), {})

    def test_a_subsidiary_net_worth_is_left_out(self):
        rows = lambda a, b: [["Particulars", "Fiscal 2026", "Fiscal 2025"], ["Net worth", a, b]]
        self.assertNotIn("net_worth", annual_figures([self.STATED, table("x_t1", rows("2,043.65", "3,117.12"))], "₹ million"))
        self.assertEqual(annual_figures([self.STATED, table("x_t1", rows("19,900.00", "23,000.00"))], "₹ million")["net_worth"]["FY2026"]["value"], 19900.0)


class Questions(unittest.TestCase):
    def test_a_loss_is_a_question_about_profit_after_tax(self):
        self.assertEqual(concepts_in_query("What was the net loss in FY2026 and FY2025?"), ["pat"])
        self.assertEqual(concepts_in_query("What was the loss before tax?"), ["pbt"])
        self.assertEqual(concepts_in_query("What are the impairment loss policies?"), [])

    def test_total_equity_stands_in_for_net_worth_with_a_warning(self):
        facts = {"total_equity": {"FY2026": {"value": 20185.93, "unit": "₹ million", "source_id": "x_st1", "page": 96}}}
        text = prompt_block(compute("What was the net worth in FY2026?", facts))
        self.assertIn("Total equity FY2026: 20,185.93", text)
        self.assertIn("subsidiary's name is not the company's", text)
        self.assertNotIn("NOTE", prompt_block(compute("What was total equity in FY2026?", facts)))


class CoverAndRisks(unittest.TestCase):
    def test_a_footnote_mark_after_the_name(self):
        self.assertEqual(detect_company("Abridged Prospectus)\nOSWAL CABLES LIMITED24 \nRED HERRING PROSPECTUS"), "Oswal Cables Limited")

    def test_a_risk_that_opens_with_several_percentages(self):
        text = """SECTION II – RISK FACTORS
1. Our business depends on lenders who may withdraw.
2.
39.36%, 36.41% and 38.53% of our personal loans were made in a few states.
3. We may not be able to raise further capital when needed."""
        self.assertEqual([r["number"] for r in extract_risk_factors([{"page": 29, "text": text}])], [1, 2, 3])


class Litigation(unittest.TestCase):
    HEAD = ["Name", None, "Criminal Proceedings", "Tax Proceedings", "Regulatory Proceedings", None, "Disciplinary actions", "Material civil", "Amount"]

    def test_a_group_title_is_not_a_heading(self):
        rows = [self.HEAD, [None, "Company", None, None, None, None, None, None, None],
                ["By our Company", None, "Nil", "N.A.", "N.A.", "N.A.", None, "1", "Unascertainable"],
                ["Against our Company", None, "Nil", "6$^", "1@", "N.A.", None, "Nil", "0.21"],
                [None, "Promoters", None, None, None, None, None, None, None],
                ["Against our Promoters", None, "1&", "6#", "Nil", "Nil", None, "Nil", "95.02"]]
        by = {s["party"]: s["counts"] for s in read_summary(rows)}
        self.assertEqual(list(by), ["By our Company", "Against our Company", "Against our Promoters"])
        self.assertEqual(by["Against our Company"], {"Criminal Proceedings": "Nil", "Tax Proceedings": "6$^", "Regulatory Proceedings": "1@",
                                                     "Disciplinary actions": "N.A.", "Material civil": "Nil", "Amount": "0.21"})


if __name__ == "__main__":
    unittest.main()
