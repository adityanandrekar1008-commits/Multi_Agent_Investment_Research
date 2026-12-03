"""Web app back end: saved reports, watchlist, research jobs, search, prices,
downloads and pages (offline: fake provider, no LLM, temporary database).

Run: python -m unittest discover -s tests -t .
"""

import os
import tempfile
import threading
import time
import unittest
from unittest import mock

os.environ["AGENTS_USE_LLM"] = "0"

from src.agents import manager  # noqa: E402
from src.api.jobs import JobManager  # noqa: E402
from src.api.store import Store, headline  # noqa: E402
from tests.test_agents import AgentProvider, yahoo_item  # noqa: E402
from tests.test_analyze_offline import RAW  # noqa: E402

HAVE_DATA = (RAW / "AAPL_income_statement.csv").exists()


def research_payload(symbol="AAPL", level="moderate", status="ok"):
    return {
        "schema_version": "research_report/1.0", "status": status,
        "generated_at": "2026-12-01T10:00:00+00:00", "request": {"input": symbol},
        "company": {"symbol": symbol, "name": f"{symbol} Inc."} if status == "ok" else None,
        "agents": {
            "quantitative_risk": {"data": {"distress": {"status": "available",
                                                        "riskier_than_percent_of_training": 42}}},
            "market": {"data": {"return_12m": 0.1, "relative_return_12m": -0.02,
                                "benchmark": "^GSPC"}},
            "news": {"data": {"average_sentiment": 0.2, "relevant_articles": 7}},
        },
        "manager": {"attention_level": level, "key_findings": [
            {"agent": "market", "direction": "negative", "severity": "medium"},
            {"agent": "news", "direction": "positive", "severity": "info"}]},
        "analysis": {"metrics": {"latest_period": "2026-09-30", "currency": "USD",
                                 "latest": {"ratios": {"net_income_margin": 0.25},
                                            "changes": {"revenue_change_yoy": 0.05}}},
                     "risk_flags": {"summary": {"triggered": 1, "evaluated": 10}}},
        "error": None if status == "ok" else {"code": "unknown_company", "message": "x"},
    }


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self.tmp.name, "app.db"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_list_latest_delete(self):
        first = self.store.save_report("research", research_payload("AAPL", "low"))
        second = self.store.save_report("research", research_payload("AAPL", "high"))
        self.store.save_report("research", research_payload("MSFT"))
        self.assertIsNone(self.store.save_report("research", research_payload(status="error")))
        self.assertEqual(self.store.count_reports(), 3)
        self.assertEqual([r["symbol"] for r in self.store.list_reports()], ["MSFT", "AAPL", "AAPL"])
        self.assertEqual(len(self.store.list_reports(symbol="aapl")), 2)
        latest = self.store.latest_report("aapl")
        self.assertEqual(latest["id"], second)
        self.assertEqual(latest["summary"]["attention_level"], "high")
        self.assertEqual(latest["payload"]["manager"]["attention_level"], "high")
        self.assertIsNone(self.store.latest_report("AAPL", kind="analysis"))
        self.assertTrue(self.store.delete_report(first))
        self.assertFalse(self.store.delete_report(first))
        self.assertIsNone(self.store.get_report(first))
        with self.assertRaises(ValueError):
            self.store.save_report("other", research_payload())

    def test_headline_numbers(self):
        h = headline("research", research_payload())
        self.assertEqual(h["attention_level"], "moderate")
        self.assertEqual(h["negative_findings"], {"high": 0, "medium": 1, "low": 0})
        self.assertEqual(h["distress_percentile"], 42)
        self.assertEqual(h["net_income_margin"], 0.25)
        self.assertEqual(h["flags_triggered"], 1)
        self.assertEqual(h["news_sentiment"], 0.2)

    def test_watchlist(self):
        self.store.add_to_watchlist("aapl", "Apple Inc.")
        self.store.add_to_watchlist("AAPL")  # keeps the name
        self.store.add_to_watchlist("MSFT", "Microsoft")
        self.store.save_report("research", research_payload("AAPL"))
        items = self.store.watchlist()
        self.assertEqual([w["symbol"] for w in items], ["AAPL", "MSFT"])
        self.assertEqual(items[0]["name"], "Apple Inc.")
        self.assertEqual(items[0]["latest"]["summary"]["attention_level"], "moderate")
        self.assertIsNone(items[1]["latest"])
        self.assertTrue(self.store.in_watchlist("msft"))
        self.assertTrue(self.store.remove_from_watchlist("msft"))
        self.assertFalse(self.store.remove_from_watchlist("MSFT"))


def wait_for(jobs, job_id, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        job = jobs.get(job_id)
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


class JobManagerTests(unittest.TestCase):
    def test_steps_progress_and_save(self):
        release = threading.Event()
        seen = []

        def fake_research(company, on_step):
            on_step("resolve", {"symbol": "AAPL", "name": "Apple Inc."})
            on_step("market", {"market": {"status": "ok", "seconds": 1.0}})
            release.wait(5)
            on_step("news", {"news": {"status": "partial", "seconds": 2.0}})
            on_step("quantitative_risk", {"quantitative_risk": {"status": "ok", "seconds": 3.0}})
            on_step("manager", {"report": {}})
            return research_payload("AAPL")

        jobs = JobManager(fake_research, lambda r: seen.append(r) or 7, workers=1)
        job = jobs.submit("  aapl ")
        time.sleep(0.2)
        running = jobs.get(job["id"])
        self.assertEqual(running["status"], "running")
        self.assertEqual(running["steps"]["resolve"]["state"], "done")
        self.assertEqual(running["steps"]["market"]["state"], "done")
        self.assertEqual(running["steps"]["news"]["state"], "running")
        self.assertEqual(running["symbol"], "AAPL")
        self.assertIsNone(running["report"])
        # a second request for the same company joins the running job
        self.assertEqual(jobs.submit("AAPL")["id"], job["id"])
        release.set()
        done = wait_for(jobs, job["id"])
        self.assertEqual(done["status"], "done")
        self.assertEqual(done["report_id"], 7)
        self.assertEqual(done["steps"]["news"], {"state": "done", "status": "partial", "seconds": 2.0})
        self.assertEqual(done["steps"]["manager"]["state"], "done")
        self.assertEqual(done["report"]["company"]["symbol"], "AAPL")
        self.assertEqual(len(seen), 1)
        jobs.shutdown()

    def test_unknown_company_and_crash(self):
        def fake_research(company, on_step):
            if company == "boom":
                raise RuntimeError("kaput")
            on_step("resolve", {"error": {"code": "unknown_company"}})
            on_step("manager", {"report": {}})
            return research_payload(status="error")

        jobs = JobManager(fake_research, lambda r: None, workers=1)
        bad = wait_for(jobs, jobs.submit("ZZZ")["id"])
        self.assertEqual(bad["status"], "error")
        self.assertEqual(bad["error"]["code"], "unknown_company")
        self.assertEqual(bad["steps"]["resolve"]["state"], "error")
        self.assertEqual(bad["steps"]["market"]["state"], "skipped")
        crash = wait_for(jobs, jobs.submit("boom")["id"])
        self.assertEqual(crash["error"]["code"], "internal_error")
        self.assertIn("kaput", crash["error"]["message"])
        self.assertIsNone(jobs.get("nope"))
        jobs.shutdown()


@unittest.skipUnless(HAVE_DATA, "committed data needed")
class StreamingGraphTests(unittest.TestCase):
    def test_on_step_reports_every_node(self):
        nodes = []
        with tempfile.TemporaryDirectory() as tmp:
            report = manager.run_research("AAPL", provider=AgentProvider(), output_root=tmp,
                                          use_google_news=False,
                                          on_step=lambda n, u: nodes.append(n))
        self.assertEqual(report["status"], "ok")
        self.assertEqual(nodes[0], "resolve")
        self.assertEqual(nodes[-1], "manager")
        self.assertEqual(set(nodes), {"resolve", "quantitative_risk", "market", "news", "manager"})


class SearchProvider(AgentProvider):
    def search(self, query, limit=10):
        if "reli" not in query.lower():
            return []
        return [
            {"symbol": "RELIANCE.NS", "longname": "Reliance Industries Limited",
             "exchDisp": "NSE", "quoteType": "EQUITY", "sectorDisp": "Energy"},
            {"symbol": "RELI", "shortname": "Reliance Fund", "quoteType": "ETF"},
            {"symbol": "RS", "shortname": "Reliance, Inc.", "exchange": "NYQ", "quoteType": "EQUITY"},
        ]


@unittest.skipUnless(HAVE_DATA, "committed data needed")
class AppApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from src.api.app import create_app
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app(
            output_root=self.tmp.name, use_google_news=False,
            provider_factory=lambda: SearchProvider(news_items=[yahoo_item("Apple beats estimates")]),
            db_path=os.path.join(self.tmp.name, "app.db"))
        self.client = TestClient(self.app)

    def tearDown(self):
        self.app.state.jobs.shutdown()
        self.tmp.cleanup()

    def run_job(self, company):
        r = self.client.post("/api/jobs/research", json={"company": company})
        self.assertEqual(r.status_code, 202)
        job = r.json()
        for _ in range(300):
            job = self.client.get(f"/api/jobs/{job['id']}").json()
            if job["status"] in ("done", "error"):
                return job
            time.sleep(0.05)
        self.fail("job did not finish")

    def test_research_job_saves_report_and_downloads(self):
        job = self.run_job("AAPL")
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["symbol"], "AAPL")
        self.assertTrue(all(s["state"] == "done" for s in job["steps"].values()))
        self.assertEqual(job["report"]["schema_version"], "research_report/1.0")

        latest = self.client.get("/api/reports/latest", params={"symbol": "aapl"})
        self.assertEqual(latest.status_code, 200)
        report_id = latest.json()["id"]
        self.assertEqual(report_id, job["report_id"])
        listing = self.client.get("/api/reports").json()
        self.assertEqual(listing["total"], 1)
        self.assertEqual(listing["reports"][0]["summary"]["attention_level"],
                         job["report"]["manager"]["attention_level"])
        self.assertNotIn("payload", listing["reports"][0])

        md = self.client.get(f"/api/reports/{report_id}/download", params={"format": "md"})
        self.assertEqual(md.status_code, 200)
        self.assertIn("attachment", md.headers["content-disposition"])
        self.assertIn("# Research report: Apple Inc. (AAPL)", md.text)
        self.assertIn("## Key findings", md.text)
        self.assertIn("\n### Risk flags (rule-based)", md.text)  # embedded analysis, demoted
        js = self.client.get(f"/api/reports/{report_id}/download", params={"format": "json"})
        self.assertEqual(js.json()["company"]["symbol"], "AAPL")
        self.assertEqual(self.client.get(f"/api/reports/{report_id}/download",
                                         params={"format": "pdf"}).status_code, 422)

        self.assertEqual(self.client.delete(f"/api/reports/{report_id}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/reports/{report_id}").status_code, 404)
        self.assertEqual(self.client.delete(f"/api/reports/{report_id}").status_code, 404)
        self.assertEqual(self.client.get("/api/reports/latest", params={"symbol": "AAPL"}).status_code, 404)

    def test_job_errors(self):
        job = self.run_job("ZZZQXNOTREAL")
        self.assertEqual(job["status"], "error")
        self.assertEqual(job["error"]["code"], "unknown_company")
        self.assertIsNone(job["report_id"])
        self.assertEqual(self.client.post("/api/jobs/research", json={"company": "  "}).status_code, 400)
        self.assertEqual(self.client.get("/api/jobs/doesnotexist").status_code, 404)

    def test_sync_endpoints_save_reports(self):
        self.assertEqual(self.client.get("/api/analyze", params={"company": "AAPL"}).status_code, 200)
        r = self.client.get("/api/research", params={"company": "AAPL"})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.headers["x-report-id"].isdigit())
        kinds = sorted(x["kind"] for x in self.client.get("/api/reports").json()["reports"])
        self.assertEqual(kinds, ["analysis", "research"])
        only = self.client.get("/api/reports", params={"kind": "analysis"}).json()["reports"]
        self.assertEqual([x["kind"] for x in only], ["analysis"])
        self.assertEqual(self.client.get("/api/reports", params={"kind": "bad"}).status_code, 400)
        md = self.client.get(f"/api/reports/{only[0]['id']}/download", params={"format": "md"})
        self.assertEqual(md.status_code, 200)

    def test_search_and_prices(self):
        res = self.client.get("/api/search", params={"q": "reliance"}).json()
        self.assertEqual([x["symbol"] for x in res["results"]], ["RELIANCE.NS", "RS"])
        self.assertEqual(res["results"][0]["name"], "Reliance Industries Limited")
        self.assertEqual(self.client.get("/api/search", params={"q": " "}).json()["results"], [])

        p = self.client.get("/api/prices", params={"symbol": "aapl", "period": "2y"})
        self.assertEqual(p.status_code, 200)
        body = p.json()
        self.assertEqual(body["symbol"], "AAPL")
        self.assertEqual(body["benchmark"], "^GSPC")
        self.assertGreater(len(body["prices"]), 400)
        self.assertEqual(len(body["prices"][0]), 2)
        self.assertGreater(len(body["benchmark_prices"]), 400)
        self.assertEqual(self.client.get("/api/prices", params={"symbol": "AA PL"}).status_code, 400)
        self.assertEqual(self.client.get("/api/prices", params={"symbol": "AAPL", "period": "9y"}).status_code, 400)

    def test_watchlist_endpoints(self):
        r = self.client.post("/api/watchlist", json={"symbol": "tcs.ns", "name": "TCS"})
        self.assertEqual(r.json()["watchlist"][0]["symbol"], "TCS.NS")
        self.assertEqual(len(self.client.get("/api/watchlist").json()["watchlist"]), 1)
        self.assertEqual(self.client.post("/api/watchlist", json={"symbol": "bad symbol!"}).status_code, 400)
        self.assertEqual(self.client.delete("/api/watchlist/TCS.NS").json()["watchlist"], [])
        self.assertEqual(self.client.delete("/api/watchlist/TCS.NS").status_code, 404)

    def test_pages_and_static_files(self):
        home = self.client.get("/")
        self.assertIn("text/html", home.headers["content-type"])
        self.assertIn("/static/js/main.js", home.text)
        self.assertIn("Company analysis", self.client.get("/test").text)
        for path in ("/static/js/main.js", "/static/js/pages/company.js", "/static/css/app.css"):
            self.assertEqual(self.client.get(path).status_code, 200, path)
        self.assertEqual(self.client.get("/favicon.ico").headers["content-type"], "image/svg+xml")
        health = self.client.get("/health").json()
        self.assertEqual(health["saved_reports"], 0)
        self.assertIn("version", health)


class ProviderSearchRetryTests(unittest.TestCase):
    def test_empty_search_clears_cache_and_retries(self):
        from src.data_collection.provider import YahooFinanceProvider

        provider = YahooFinanceProvider.__new__(YahooFinanceProvider)
        provider._statements, provider._profiles = {}, {}
        provider._yf = mock.Mock()
        provider._yf.Search.side_effect = [mock.Mock(quotes=[]),
                                           mock.Mock(quotes=[{"symbol": "INFY"}])]
        self.assertEqual(provider.search("Infosys Limited"), [{"symbol": "INFY"}])
        provider._yf.data.YfData.cache_get.cache_clear.assert_called_once()
        self.assertEqual(provider._yf.Search.call_count, 2)


if __name__ == "__main__":
    unittest.main()
