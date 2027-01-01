"""A visitor's filings on the server: used for one request, never kept, never mixed with others."""
import gzip
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))

from fastapi.testclient import TestClient

import index
import limits

client = TestClient(index.app)


def filing(folder, company="HDB Financial Services Limited"):
    d = ROOT / "data" / "processed" / folder
    pages = json.loads((d / "pages.json").read_text(encoding="utf-8"))
    tables = json.loads((d / "tables.json").read_text(encoding="utf-8"))
    return {"company": company, "document_type": pages[0]["document_type"], "filing_date": pages[0]["filing_date"],
            "pages": [p["text"] for p in pages],
            "tables": [{"page": t["page"], "kind": "t", "rows": t["rows"]} for t in tables]}


def send(url, **body):
    return client.post(url, content=gzip.compress(json.dumps(body).encode()))


def leftovers():
    return list(Path(tempfile.gettempdir()).glob("filing_*"))


class TestOwnFilings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.draft, cls.final = filing("hdb_financial_services_drhp"), filing("hdb_financial_services_rhp")

    def ask(self, fail=None, finish="stop", text="Revenue grew.", **body):
        """Runs the real path up to the AI call, which is replaced. Returns the response and what the model was sent."""
        sent = {}

        def create(**kw):
            sent.update(kw)
            if fail:
                raise RuntimeError(fail)
            return mock.Mock(choices=[mock.Mock(finish_reason=finish, message=mock.Mock(content=text))])
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "test"}), mock.patch("groq.Groq") as groq:
            groq.return_value.chat.completions.create.side_effect = create
            return send("/api/own/research", **body), sent

    def test_figures_and_sources_come_from_the_sent_filing(self):
        r, sent = self.ask(query="What was the revenue growth?", filings=[self.final])
        d = r.json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(d["calculation"]["items"][-1]["change_pct"], 15.02)
        self.assertTrue(all(s["source_id"].startswith("hdb_financial_services_rhp_p") for s in d["sources"]))
        self.assertIn("HDB Financial Services Limited", sent["messages"][0]["content"])

    def test_nothing_is_kept(self):
        before = leftovers()
        self.ask(query="What was the revenue growth?", filings=[self.final])
        self.ask(query="What was the revenue growth?", filings=[self.final], fail="boom")
        self.assertEqual(leftovers(), before)
        self.assertEqual(index.cached_comparison.__globals__["_compare"].cache_info().currsize, 0)

    def test_compare_matches_the_bundled_report(self):
        d = send("/api/own/compare", filings=[self.draft, self.final]).json()
        want = client.get("/api/compare/hdbfs_ipo").json()
        self.assertEqual((d["risk_factors"]["drhp_count"], d["risk_factors"]["rhp_count"]), (78, 85))
        self.assertEqual([f["metric"] for f in d["figures"]], [f["metric"] for f in want["figures"]])

    def test_used_up_quota_still_gives_figures(self):
        r, _ = self.ask(query="What was the revenue growth?", filings=[self.final], fail="Error code: 429 rate limit")
        d = r.json()
        self.assertIn("quota", d["answer"])
        self.assertIn("+15.02%", d["answer"])
        self.assertEqual(d["verification"]["status"], "verified")

    def test_cut_off_answer_says_so(self):
        r, _ = self.ask(query="What was the revenue growth?", filings=[self.final], finish="length")
        self.assertIn("cut short", r.json()["answer"])
        r, _ = self.ask(query="What was the revenue growth?", filings=[self.final], text="Up 15.02% [a_rhp_p1_t1, Page 1]; [a_rhp_p2")
        self.assertIn("cut short", r.json()["answer"])
        r, _ = self.ask(query="What was the revenue growth?", filings=[self.final], text="Up 15.02% [a_rhp_p1_t1, Page 1].")
        self.assertNotIn("cut short", r.json()["answer"])

    def replies(self, *answers):
        """Runs one question with these model replies in turn. Returns the response and every request made."""
        calls, left = [], list(answers)

        def create(**kw):
            calls.append(kw)
            reply = left.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return mock.Mock(choices=[mock.Mock(finish_reason="stop", message=mock.Mock(content=reply))])
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "test"}), mock.patch("groq.Groq") as groq:
            groq.return_value.chat.completions.create.side_effect = create
            return send("/api/own/research", query="What was the revenue growth?", filings=[self.final]).json(), calls

    def test_litigation_counts_come_from_the_filing_not_the_model(self):
        r, sent = self.ask(query="What litigation is currently disclosed?", filings=[self.final], text="The tax cases concern input credit.")
        answer = r.json()["answer"]
        self.assertTrue(answer.startswith("| Party | Open cases |"), answer[:200])
        self.assertTrue(answer.endswith("The tax cases concern input credit."))
        self.assertNotIn("Litigation summary, read from the table", sent["messages"][1]["content"])
        self.assertIn(answer.split("\n")[2], sent["messages"][1]["content"])  # the model sees the same rows as the reader

    def test_a_failed_check_gets_one_corrected_retry(self):
        good = "Revenue rose 15.02% [hdb_financial_services_rhp_p78_st1, Page 78]."
        bad = "Revenue rose 77.77% [hdb_financial_services_rhp_p78_st1, Page 78]."
        d, calls = self.replies(bad, good)
        self.assertIn("15.02%", d["answer"])
        self.assertEqual((len(calls), d["verification"]["issues"]), (2, []))
        self.assertIn("77.77", calls[1]["messages"][-1]["content"])
        self.assertEqual(len(self.replies(good)[1]), 1)  # nothing wrong, no second call

    def test_a_retry_that_is_no_better_keeps_the_first_answer_and_its_warning(self):
        bad = "Revenue rose 77.77% [hdb_financial_services_rhp_p78_st1, Page 78]."
        for second in (bad.replace("77.77", "66.66"), RuntimeError("boom")):
            d, _ = self.replies(bad, second)
            self.assertIn("77.77%", d["answer"])
            self.assertTrue(d["verification"]["issues"])

    def test_naming_both_filings_compares_them_whatever_the_scope(self):
        r, sent = self.ask(query="What changed between the DRHP and RHP?", document_target="latest", filings=[self.draft, self.final])
        self.assertEqual(r.json()["document_target"], "comparative")
        self.assertTrue("RULE-BASED DRHP vs RHP COMPARISON" in sent["messages"][1]["content"])
        r, _ = self.ask(query="What was the revenue growth in the RHP?", document_target="latest", filings=[self.draft, self.final])
        self.assertEqual(r.json()["document_target"], "latest")

    def test_missing_filing_is_refused_without_ai(self):
        r, sent = self.ask(query="What changed?", document_target="comparative", filings=[self.final])
        self.assertIn("no DRHP", r.json()["answer"])
        self.assertEqual(sent, {})

    def test_bad_input_is_rejected(self):
        ok = {**self.final, "pages": ["a"], "tables": []}
        cases = [b"junk", gzip.compress(b"[1]"), gzip.compress(b"0" * 41_000_000)]
        cases += [gzip.compress(json.dumps({"query": "q", "filings": f}).encode()) for f in (
            [], [ok, ok], [ok, {**ok, "document_type": "DRHP", "company": "Other Limited"}], [{**ok, "company": "  "}],
            [{**ok, "pages": [1]}], [{**ok, "document_type": "../x"}], [{**ok, "tables": [{"page": 9, "kind": "t", "rows": []}]}])]
        for raw in cases:
            self.assertEqual(client.post("/api/own/research", content=raw).status_code, 400, raw[:60])

    def test_browser_gets_the_same_code(self):
        files = client.get("/api/reader").json()["files"]
        self.assertEqual(files["ipo_core/reader.py"], (ROOT / "api/ipo_core/reader.py").read_text(encoding="utf-8"))
        self.assertTrue(all(name.startswith("ipo_core/") for name in files))


class TestLimit(unittest.TestCase):
    def test_hourly_limit_per_visitor(self):
        ask = lambda ip, now: limits.too_many_questions(mock.Mock(headers={"x-forwarded-for": ip} if ip else {}), now)
        with mock.patch.dict(os.environ, {"QUESTIONS_PER_HOUR": "2"}):
            self.assertEqual([bool(ask("1.1.1.1", t)) for t in (1, 2, 3)], [False, False, True])
            self.assertIsNone(ask("2.2.2.2", 3))
            self.assertIsNone(ask("1.1.1.1", 3700))
            self.assertIsNone(ask(None, 3))


if __name__ == "__main__":
    unittest.main()
