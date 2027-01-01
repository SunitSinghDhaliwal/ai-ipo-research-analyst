"""Regression tests for wrong answers reproduced on the real filings."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))
for sub in ("src", "src/retrieval", "src/generation", "src/tools", "src/agents"):
    sys.path.insert(0, str(ROOT / sub))

from ipo_core.facts import compute, load_facts, years_in_query
from ipo_core.figures import column_periods, detect_unit, parse_period, row_values

PROCESSED = ROOT / "data" / "processed"


class TestPeriods(unittest.TestCase):
    def test_labels(self):
        for text, want in [("Fiscal 2026", "FY2026"), ("FY26", "FY2026"), ("March 31, 2025", "FY2025"), ("2024-25", "FY2025"),
                           ("For the six months period ended September 30, 2024", "6M Sep 2024"), ("September 30, 2024", "Sep 2024"),
                           ("Particulars", None)]:
            self.assertEqual(parse_period(text), want, text)

    def test_merged_header_offset_from_numbers(self):
        rows = [["Particulars", None, "For Fiscal", None, None, None, None], [None, None, "2025", None, "2024", None, "2023"],
                ["Profit after tax", "21,759.2", None, "24,608.4", None, "19,593.5", None]]
        periods, start = column_periods(rows)
        self.assertEqual(row_values(rows[start], periods), {"FY2025": 21759.2, "FY2024": 24608.4, "FY2023": 19593.5})

    def test_unstated_year_is_dropped(self):
        rows = [["Particulars", "Amount"], ["Profit after tax", "500.0"]]
        periods, start = column_periods(rows)
        self.assertEqual(row_values(rows[start], periods), {})

    def test_side_by_side_companies_are_dropped(self):
        rows = [["Particulars", "Fiscal 2026", "Fiscal 2025", "Fiscal 2026", "Fiscal 2025"], ["Total assets", "1,000", "900", "5,000", "4,000"]]
        periods, start = column_periods(rows)
        self.assertEqual(row_values(rows[start], periods), {})

    def test_units(self):
        self.assertEqual(detect_unit("(₹ in crore)"), "₹ crore")
        self.assertEqual(detect_unit("in ₹ lakhs"), "₹ lakh")
        self.assertIsNone(detect_unit("Particulars Fiscal 2025"))


class TestFacts(unittest.TestCase):
    """Expected values were read from the filings' own summary tables."""

    def test_headline_figures(self):
        want = {"hdbfs_ipo": {"revenue": {"FY2025": 163002.8, "FY2024": 141711.2}, "pat": {"FY2025": 21759.2, "FY2024": 24608.4}},
                "moel_ipo": {"revenue": {"FY2026": 22115.37, "FY2025": 18832.99}, "pat": {"FY2026": 862.22, "FY2025": 870.81}}}
        for ipo, concepts in want.items():
            facts = load_facts(PROCESSED, ipo)
            for c, years in concepts.items():
                for y, v in years.items():
                    self.assertEqual(facts[c][y]["value"], v, (ipo, c, y))

    def test_growth_matches_the_rate_the_filing_prints(self):
        facts = load_facts(PROCESSED, "hdbfs_ipo")
        last = lambda q: compute(q, facts)["items"][-1]["change_pct"]
        self.assertEqual(last("revenue growth"), 15.02)   # HDB RHP page 44
        self.assertEqual(last("profit growth"), -11.58)   # HDB RHP page 44

    def test_unreported_year_is_missing_not_zero(self):
        calc = compute("revenue growth from FY2025 to FY2026", load_facts(PROCESSED, "hdbfs_ipo"))
        self.assertEqual(calc["items"], [])
        self.assertEqual(calc["missing"], ["Revenue from operations for FY2026"])

    def test_years_in_query(self):
        self.assertEqual(years_in_query("from FY25 to fiscal 2026"), ["FY2025", "FY2026"])


class TestAgentDispatch(unittest.TestCase):
    def test_growth_never_substitutes_a_year(self):
        from financial_agent import FinancialFinding, detect_and_execute_financial_calculation as run
        f = [FinancialFinding(metric="Revenue", concept="revenue", period=p, value=v, source_id="s", page=1, raw_label="Revenue from operations")
             for p, v in (("FY2024", 100.0), ("FY2025", 110.0))]
        self.assertTrue(run("revenue growth from FY2025 to FY2026", f).missing_data)
        res = run("What was the company's revenue and revenue growth?", f)
        self.assertAlmostEqual(res.calculation_result["percentage_growth"], 10.0)


if __name__ == "__main__":
    unittest.main()
