"""Statements read from page text, and tables that describe something else being ignored."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

from ipo_core.facts import compute
from ipo_core.figures import annual_figures, strict_concept
from ipo_core.filing_diff import extract_risk_factors
from ipo_core.reader import build_records, detect_company
from ipo_core.statements import find_statements

PROFIT = """90
SUMMARY OF PROFIT AND LOSS
(in ₹ million)
Particulars
For the six-month period ended
For the Financial Year ended
September 30,
2026
March 31, 2026 March 31, 2025
Income
Revenue from operations
600.00
1,000.00
800.00
Total income
610.00 1,010.00 805.00
Restated (Loss) before tax for the
period / year before exceptional items
(50.00)
(70.00)
(90.00)
Restated Profit / (Loss) after tax for
the period / year
10.00
(100.00)
(90.00)
"""
SUBSIDIARY = {"page": 9, "kind": "t", "rows": [["Particulars", "Fiscal 2026", "Fiscal 2025"], ["Profit/ (loss) after tax", "(6.20)", "(2.65)"], ["EBITDA", "(5.00)", "(2.00)"]]}
GROUP = {"page": 7, "kind": "t", "rows": [["Particulars", "Fiscal 2026", "Fiscal 2025"], ["Revenue from operations", "1,000.00", "800.00"], ["EBITDA", "55.00", "44.00"]]}


def figures(pages, tables):
    filing = {"company": "Acme Limited", "document_type": "RHP", "pages": pages, "tables": tables}
    return annual_figures(build_records(filing, True)["tables"], "₹ million")


class TestStatements(unittest.TestCase):
    def test_reads_columns_and_wrapped_labels(self):
        [st] = find_statements(["cover", PROFIT])
        self.assertEqual(st["page"], 2)
        self.assertEqual(st["rows"][0], ["Particulars", "September 2026", "March 2026", "March 2025"])
        f = figures(["cover", PROFIT], [])
        self.assertEqual((f["pat"]["FY2026"]["value"], f["pat"]["FY2025"]["value"]), (-100.0, -90.0))
        self.assertNotIn("pbt", f)  # before exceptional items is not the headline figure
        self.assertEqual(f["pat"]["FY2026"]["source_id"], "acme_rhp_p2_st1")

    def test_statements_of_other_entities_and_unclear_columns_are_skipped(self):
        for title in ("SUMMARY OF UNAUDITED PRO FORMA CONSOLIDATED STATEMENT OF PROFIT AND LOSS", "STANDALONE STATEMENT OF PROFIT AND LOSS"):
            self.assertEqual(find_statements([PROFIT.replace("SUMMARY OF PROFIT AND LOSS", title)]), [])
        self.assertEqual(find_statements([PROFIT.replace("March 31, 2025", "March 31, 2026")]), [])
        self.assertEqual(find_statements([PROFIT.replace("March 31, 2025", "2025")]), [])

    def test_subsidiary_table_is_ignored(self):
        f = figures(["cover", PROFIT], [SUBSIDIARY, GROUP])
        self.assertEqual(f["pat"]["FY2026"]["value"], -100.0)
        self.assertEqual(f["ebitda"]["FY2026"]["value"], 55.0)

    def test_units_are_compared_on_one_scale(self):
        crore = {"page": 5, "kind": "t", "rows": [["Particulars (₹ in crore)", "Fiscal 2026", "Fiscal 2025"], ["Revenue from operations", "100.00", "80.00"], ["EBITDA", "5.50", "4.40"]]}
        self.assertEqual(figures(["cover", PROFIT], [crore])["ebitda"]["FY2026"]["value"], 5.5)

    def test_labels(self):
        for label, concept in (("Restated profit before tax (V - VI = VII)", "pbt"), ("Restated (Loss) after tax for the year", "pat"),
                               ("Total Income (i)", "total_income"), ("Total equity", "total_equity"), ("Net Worth(2)", "net_worth"),
                               ("Profit for the year attributable to", None), ("Profit before tax from continuing operations", None)):
            self.assertEqual(strict_concept(label), concept, label)

    def test_net_worth_question_falls_back_to_total_equity_by_name(self):
        per = {y: {"value": v, "unit": "₹ million", "source_id": "a_rhp_p1_st1", "page": 1} for y, v in (("FY2025", 10.0), ("FY2026", 12.0))}
        self.assertEqual(compute("How did net worth change?", {"total_equity": per})["items"][0]["metric"], "Total equity")
        self.assertEqual(compute("How did net worth change?", {"total_equity": per, "net_worth": per})["items"][0]["metric"], "Net worth")

    def test_former_name_on_the_cover(self):
        self.assertEqual(detect_company("NAVI LIMITED (FORMERLY KNOWN AS NAVI TECHNOLOGIES LIMITED)\nCORPORATE IDENTITY NUMBER: U1"), "Navi Limited")

    def test_risk_that_starts_with_a_number(self):
        text = "SECTION II: RISK FACTORS\n1. \nWe lease all our branches and service centres.\n2. \n84.33% of our branches are in four states.\n3. \nThere are outstanding legal proceedings."
        self.assertEqual(len(extract_risk_factors([{"page": 20, "text": text}])), 3)


if __name__ == "__main__":
    unittest.main()
