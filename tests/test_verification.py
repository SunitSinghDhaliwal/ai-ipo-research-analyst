import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))

from ipo_core.facts import compute, load_facts
from ipo_core.filing_diff import cached_comparison, comparison_prompt
from ipo_core.facts import fact_sources
from ipo_core.verify import material_numbers, verify_answer

PROCESSED = ROOT / "data" / "processed"
SOURCES = [{"source_id": "hdbfs_rhp_p44_t1", "page": 44, "text": "Profit after tax | 21,759.2 | 24,608.4\nGrowth | -11.58 | 25.59"},
           {"source_id": "hdbfs_rhp_p56_t2", "page": 56, "text": "Revenue from operations 163,002.8 141,711.2"}]


class TestVerifier(unittest.TestCase):
    def check(self, text, calc=None):
        return verify_answer(text, SOURCES, calc)

    def types(self, text):
        return [i["type"] for i in self.check(text)["issues"]]

    def test_correct_answer_passes(self):
        r = self.check("Profit was ₹21,759.2 million in FY2025 [hdbfs_rhp_p44_t1, Page 44].")
        self.assertEqual((r["status"], r["numbers_verified"], r["citations_valid"]), ("verified", 1, 1))

    def test_all_citation_styles(self):
        for c in ("[Source: hdbfs_rhp_p44_t1, Page 44]", "【hdbfs_rhp_p44_t1, Page 44】", "[Source: Page 44, hdbfs_rhp_p44_t1]", "【hdbfs_rhp_p44_t1】"):
            self.assertEqual(self.check(f"Profit 21,759.2 {c}")["citations_valid"], 1, c)

    def test_invented_number(self):
        self.assertEqual(self.types("Profit was 21,999.9 million [hdbfs_rhp_p44_t1, Page 44]."), ["unsupported_number"])

    def test_number_from_the_wrong_source(self):
        self.assertEqual(self.types("Revenue was 163,002.8 [hdbfs_rhp_p44_t1, Page 44]."), ["misattributed_number"])

    def test_bad_citations(self):
        self.assertEqual(self.types("It grew [hdbfs_rhp_p999_t1, Page 999]."), ["unknown_source"])
        self.assertEqual(self.types("It grew [hdbfs_rhp_p44_t1, Page 45]."), ["wrong_page"])

    def test_rounding_and_unit_conversion(self):
        for t in ("₹21,759 million", "₹2,175.92 crore", "-11.6%"):
            self.assertEqual(self.types(f"{t} [hdbfs_rhp_p44_t1, Page 44]"), [], t)

    def test_years_and_dates_are_not_figures(self):
        self.assertEqual(material_numbers("In FY2025, on March 31, 2025 and Fiscal 2024, 3 risks"), [])

    def test_formula_constant_and_page_lists_are_not_figures(self):
        self.assertEqual(material_numbers("(24,137.1 / 1,068,775.8) × 100, see pages 305, 53 and 278"), ["24,137.1", "1,068,775.8"])

    def test_restated_in_larger_units(self):
        check = lambda text, src: verify_answer(text, [{"source_id": "a_p1_c1", "page": 1, "text": src}])["numbers_verified"]
        self.assertEqual(check("Revenue reached ₹1.47 trillion [a_p1_c1, Page 1]", "1,468,853"), 1)
        self.assertEqual(check("An offer of ₹100 billion [a_p1_c1, Page 1]", "₹100,000.0 million"), 1)
        self.assertEqual(check("Revenue reached ₹1.57 trillion [a_p1_c1, Page 1]", "1,468,853"), 0)
        self.assertEqual(check("Debt of ₹2.0 billion [a_p1_c1, Page 1]", "March 31, 2025"), 0)

    def test_model_doing_its_own_arithmetic_is_flagged(self):
        self.assertEqual(self.types("Profit fell by 2,849.2 million [hdbfs_rhp_p44_t1, Page 44]."), ["unsupported_number"])

    def test_python_results_count_as_evidence(self):
        calc = compute("revenue growth", load_facts(PROCESSED, "hdbfs_ipo"))
        self.assertEqual(self.check("Revenue grew 15.02%.", calc)["numbers_verified"], 1)


class TestFilingComparison(unittest.TestCase):
    def setUp(self):
        self.c = cached_comparison(PROCESSED, "hdbfs_ipo")

    def test_risk_counts(self):
        r = self.c["risk_factors"]
        self.assertEqual((r["drhp_count"], r["rhp_count"]), (78, 85))
        self.assertEqual(r["matched"] + len(r["added"]), r["rhp_count"])
        self.assertEqual(r["matched"] + len(r["dropped"]), r["drhp_count"])

    def test_promoter_risk_was_split_out_and_promoted(self):
        top = self.c["risk_factors"]["added"][0]
        self.assertEqual((top["number"], top["related"], top["closest"]["number"]), (1, True, 5))

    def test_nothing_restated_between_filings(self):
        self.assertFalse([f for f in self.c["figures"] if f["kind"] == "changed"])

    def test_every_new_risk_has_a_real_source(self):
        added = cached_comparison(PROCESSED, "hdbfs_ipo")["risk_factors"]["added"]
        sources = {s["source_id"]: s for s in fact_sources({"items": []}, PROCESSED, "hdbfs_ipo", "comparative")}
        text = comparison_prompt(PROCESSED, "hdbfs_ipo")
        for r in added:
            self.assertEqual(sources[r["source_id"]]["page"], r["page"])
            self.assertIn(r["heading"][:25], " ".join(sources[r["source_id"]]["text"].split()))
            self.assertIn(f"[{r['source_id']}, Page {r['page']}]", text)

    def test_prior_year_is_never_presented_as_the_draft_figure(self):
        text = comparison_prompt(PROCESSED, "hdbfs_ipo")
        self.assertIn("Revenue from operations: FY2024 141,711.2, FY2025 163,002.8", text)
        self.assertIn("NOT differences between the DRHP and the RHP", text)
        self.assertIn("20 headline figures identical, 0 restated", text)
        self.assertIn("reported results, not projections", text)

    def test_single_filing_has_no_comparison(self):
        self.assertIsNone(cached_comparison(PROCESSED, "moel_ipo"))


if __name__ == "__main__":
    unittest.main()
