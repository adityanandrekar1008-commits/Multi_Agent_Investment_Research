"""Web application and HTTP API (FastAPI).

    python main.py api                     -> http://127.0.0.1:8000  (API docs at /docs)

Pages
  GET /                                the research web app (dashboard, company
                                       pages, compare, history, model)
  GET /test                            the original developer test page

Research
  GET  /api/analyze?company=AAPL       company_analysis/1.0 (financials, risk flags)
  GET  /api/research?company=AAPL      research_report/1.0 (all agents + manager)
  POST /api/jobs/research              {"company": "AAPL"} -> background job (202)
  GET  /api/jobs/{job_id}              job progress per agent; the report when done

Market data
  GET /api/search?q=reliance           matching listed companies (for autocomplete)
  GET /api/prices?symbol=AAPL&period=1y  daily closes for the company and its index

Saved reports and watchlist (SQLite, data/app.db)
  GET    /api/reports?symbol=&kind=&limit=&offset=
  GET    /api/reports/latest?symbol=AAPL&kind=research
  GET    /api/reports/{id}
  GET    /api/reports/{id}/download?format=json|md
  DELETE /api/reports/{id}
  GET    /api/watchlist
  POST   /api/watchlist                {"symbol": "AAPL", "name": "Apple Inc."}
  DELETE /api/watchlist/{symbol}

Other
  GET /health                          service status, model and LLM availability
  GET /api/model                       distress-model evaluation summary

Errors use the payload's coded `error` with HTTP 400 (empty input), 404
(unknown company / not a company / no data), 502 (data provider failure)
or 500 (internal error).
"""

from __future__ import annotations

import json
import re
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.agents import llm
from src.agents.manager import run_research
from src.agents.market import benchmark_for
from src.api.export import render_markdown
from src.api.jobs import JobManager
from src.api.store import KINDS, Store
from src.data_collection.provider import ProviderError, YahooFinanceProvider
from src.ml.distress import model as distress_model
from src.pipeline.analyze import analyze_company


VERSION = "2.0.0"
STATUS_BY_ERROR = {
    "empty_input": 400, "unknown_company": 404, "no_financial_data": 404,
    "not_a_company": 404, "provider_error": 502, "internal_error": 500,
}
WEB_DIR = Path(__file__).resolve().parents[1] / "web"
APP_DIR = WEB_DIR / "app"
TEST_PAGE = WEB_DIR / "index.html"
DISTRESS_EVALUATION = Path(__file__).resolve().parents[2] / "reports" / "distress" / \
    "distress_evaluation.json"
FAVICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" '
           'rx="8" fill="#2a78d6"/><path d="M7 22l6-7 5 4 7-9" fill="none" stroke="white" '
           'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>')
SYMBOL_RE = re.compile(r"^[A-Za-z0-9.\-^=&]{1,20}$")
PERIODS = ("6mo", "1y", "2y", "5y")
METHOD_LABELS = {
    "gradient_boosting": ("Gradient boosting (the model)", "model"),
    "logistic": ("Logistic regression", "model"),
    "persistence": ("Persistence: distressed now", "baseline"),
    "loss_now": ("Loss this year", "baseline"),
    "altman_z2": ("Altman Z''-score", "baseline"),
}


def _status(payload):
    if payload.get("status") == "error":
        return STATUS_BY_ERROR.get((payload.get("error") or {}).get("code"), 500)
    return 200


def _error(code, message, status=None):
    return JSONResponse({"status": "error", "error": {"code": code, "message": message,
                                                      "candidates": []}},
                        status_code=status or STATUS_BY_ERROR.get(code, 500))


class TTLCache:
    """Small thread-safe cache for search results and price series."""

    def __init__(self, seconds, max_items=256):
        self.seconds, self.max_items = seconds, max_items
        self._items, self._lock = {}, threading.Lock()

    def get(self, key):
        with self._lock:
            hit = self._items.get(key)
            if hit and time.time() - hit[0] < self.seconds:
                return hit[1]
            self._items.pop(key, None)
            return None

    def put(self, key, value):
        with self._lock:
            if len(self._items) >= self.max_items:
                oldest = min(self._items, key=lambda k: self._items[k][0])
                self._items.pop(oldest, None)
            self._items[key] = (time.time(), value)
        return value


class ResearchRequest(BaseModel):
    company: str = ""


class WatchRequest(BaseModel):
    symbol: str
    name: str | None = None


def _series(frame):
    if frame is None or frame.empty or "Close" not in frame:
        return []
    close = frame["Close"].dropna()
    return [[str(ts.date()), round(float(v), 4)] for ts, v in close.items()]


def _model_comparison():
    """AUC of the model and the simple baselines on the strictest validation."""
    if not DISTRESS_EVALUATION.exists():
        return None
    data = json.loads(DISTRESS_EVALUATION.read_text(encoding="utf-8"))
    scheme = "walk_forward_unseen_company"
    results = (data.get("results") or {}).get(scheme)
    if not results:
        return None
    subsets = {}
    for subset, label in (("all", "All companies"),
                          ("healthy_now", "Companies not in distress now")):
        block = results.get(subset) or {}
        methods = []
        for key, (name, kind) in METHOD_LABELS.items():
            metrics = block.get(key)
            if isinstance(metrics, dict) and metrics.get("roc_auc") is not None:
                methods.append({"id": key, "label": name, "kind": kind,
                                "auc": metrics["roc_auc"],
                                "ci": metrics.get("roc_auc_95ci")})
        base = (block.get("gradient_boosting") or {}).get("base_rate")
        subsets[subset] = {"label": label, "base_rate": base,
                           "best_baseline": block.get("_best_baseline"), "methods": methods}
    return {"scheme": scheme,
            "description": "Trained on earlier years, tested on later years of companies "
                           "the model never saw. AUC 0.5 = chance, 1.0 = perfect ranking.",
            "subsets": subsets}


def create_app(output_root=None, provider_factory=None, use_google_news=True, db_path=None,
               job_workers=2):
    state = {"bundle": None, "loaded": False}
    lock = threading.Lock()
    store = Store(db_path)
    search_cache, price_cache = TTLCache(3600), TTLCache(900)

    def bundle():
        with lock:
            if not state["loaded"]:
                state["bundle"] = distress_model.load_model()
                state["loaded"] = True
        return state["bundle"]

    def provider():
        return provider_factory() if provider_factory else None

    def data_provider():
        return provider_factory() if provider_factory else YahooFinanceProvider()

    def research(company, on_step=None):
        return run_research(company, provider=provider(), output_root=output_root,
                            use_google_news=use_google_news, distress_bundle=bundle(),
                            on_step=on_step)

    jobs = JobManager(research, lambda report: store.save_report("research", report),
                      workers=job_workers)

    @asynccontextmanager
    async def lifespan(_app):
        yield
        jobs.shutdown()

    app = FastAPI(title="Multi-Agent Investment Research", version=VERSION, lifespan=lifespan,
                  description="Research web app and API. Informational research output "
                              "only; not investment advice.")
    app.add_middleware(CORSMiddleware, allow_origins=["*"],
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])
    app.state.store, app.state.jobs = store, jobs

    # ------------------------------------------------------------ status

    @app.get("/health", tags=["status"])
    def health():
        b = bundle()
        return {"status": "ok", "version": VERSION,
                "distress_model": None if b is None else {
                    "model": b["meta"]["model_name"],
                    "trained_at": b["meta"]["trained_at"],
                    "training_rows": b["meta"]["training_rows"]},
                "llm_available": llm.available(),
                "saved_reports": store.count_reports()}

    # ------------------------------------------------------------ research

    @app.get("/api/analyze", tags=["research"])
    def analyze(company: str = Query("", description="Ticker or company name")):
        payload = analyze_company(company, output_root=output_root, provider=provider(),
                                  echo=lambda *a: None)
        report_id = store.save_report("analysis", payload)
        return JSONResponse(payload, status_code=_status(payload),
                            headers={"X-Report-Id": str(report_id)} if report_id else None)

    @app.get("/api/research", tags=["research"])
    def research_sync(company: str = Query("", description="Ticker or company name")):
        report = research(company)
        report_id = store.save_report("research", report)
        return JSONResponse(report, status_code=_status(report),
                            headers={"X-Report-Id": str(report_id)} if report_id else None)

    @app.post("/api/jobs/research", status_code=202, tags=["research"])
    def start_research(body: ResearchRequest):
        if not body.company.strip():
            return _error("empty_input", "Enter a ticker symbol or company name.")
        return jobs.submit(body.company)

    @app.get("/api/jobs/{job_id}", tags=["research"])
    def job_status(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            return _error("not_found", "No such job (jobs are kept in memory only).", 404)
        return job

    # ------------------------------------------------------------ market data

    @app.get("/api/search", tags=["market data"])
    def search(q: str = Query("", max_length=80), limit: int = Query(8, ge=1, le=20)):
        query = " ".join(q.split())
        if len(query) < 1:
            return {"query": query, "results": []}
        key = (query.lower(), limit)
        cached = search_cache.get(key)
        if cached is not None:
            return {"query": query, "results": cached}
        try:
            quotes = data_provider().search(query, limit=limit * 2)
        except ProviderError as exc:
            return _error("provider_error", str(exc))
        results = []
        for item in quotes:
            if item.get("quoteType") != "EQUITY" or not item.get("symbol"):
                continue
            results.append({"symbol": item["symbol"],
                            "name": item.get("longname") or item.get("shortname"),
                            "exchange": item.get("exchDisp") or item.get("exchange"),
                            "sector": item.get("sectorDisp") or item.get("sector")})
        return {"query": query, "results": search_cache.put(key, results[:limit])}

    @app.get("/api/prices", tags=["market data"])
    def prices(symbol: str = Query(...), period: str = Query("1y")):
        symbol = symbol.strip().upper()
        if not SYMBOL_RE.match(symbol):
            return _error("empty_input", "Invalid ticker symbol.", 400)
        if period not in PERIODS:
            return _error("empty_input", f"period must be one of {', '.join(PERIODS)}.", 400)
        key = (symbol, period)
        cached = price_cache.get(key)
        if cached is not None:
            return cached
        bench = benchmark_for(symbol)
        p = data_provider()
        try:
            stock = _series(p.price_history(symbol, period=period))
        except ProviderError as exc:
            return _error("provider_error", str(exc))
        if not stock:
            return _error("no_financial_data", f"No price history for {symbol}.", 404)
        try:
            index = _series(p.price_history(bench, period=period))
        except ProviderError:
            index = []
        return price_cache.put(key, {"status": "ok", "symbol": symbol, "period": period,
                                     "benchmark": bench, "prices": stock,
                                     "benchmark_prices": index})

    # ------------------------------------------------------------ saved reports

    @app.get("/api/reports", tags=["saved reports"])
    def list_reports(symbol: str | None = None, kind: str | None = None,
                     limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
        if kind and kind not in KINDS:
            return _error("empty_input", f"kind must be one of {', '.join(KINDS)}.", 400)
        return {"total": store.count_reports(),
                "reports": store.list_reports(symbol=symbol, kind=kind, limit=limit,
                                              offset=offset)}

    @app.get("/api/reports/latest", tags=["saved reports"])
    def latest_report(symbol: str = Query(...), kind: str = Query("research")):
        if kind not in KINDS:
            return _error("empty_input", f"kind must be one of {', '.join(KINDS)}.", 400)
        found = store.latest_report(symbol.strip(), kind)
        if found is None:
            return _error("not_found", f"No saved {kind} report for {symbol}.", 404)
        return found

    @app.get("/api/reports/{report_id}", tags=["saved reports"])
    def get_report(report_id: int):
        found = store.get_report(report_id)
        return found if found else _error("not_found", "No such report.", 404)

    @app.get("/api/reports/{report_id}/download", tags=["saved reports"])
    def download_report(report_id: int, format: str = Query("json", pattern="^(json|md)$")):
        found = store.get_report(report_id)
        if found is None:
            return _error("not_found", "No such report.", 404)
        stamp = (found["created_at"] or "")[:10]
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", found["symbol"])
        name = f"{safe}_{found['kind']}_{stamp}.{format}"
        if format == "md":
            body, media = render_markdown(found["kind"], found["payload"]), "text/markdown"
        else:
            body, media = json.dumps(found["payload"], indent=2, default=str), "application/json"
        return Response(body, media_type=f"{media}; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.delete("/api/reports/{report_id}", tags=["saved reports"])
    def delete_report(report_id: int):
        if not store.delete_report(report_id):
            return _error("not_found", "No such report.", 404)
        return {"status": "ok", "deleted": report_id}

    # ------------------------------------------------------------ watchlist

    @app.get("/api/watchlist", tags=["watchlist"])
    def get_watchlist():
        return {"watchlist": store.watchlist()}

    @app.post("/api/watchlist", tags=["watchlist"])
    def add_watch(body: WatchRequest):
        symbol = body.symbol.strip().upper()
        if not SYMBOL_RE.match(symbol):
            return _error("empty_input", "Invalid ticker symbol.", 400)
        store.add_to_watchlist(symbol, body.name)
        return {"status": "ok", "watchlist": store.watchlist()}

    @app.delete("/api/watchlist/{symbol}", tags=["watchlist"])
    def remove_watch(symbol: str):
        if not store.remove_from_watchlist(symbol):
            return _error("not_found", f"{symbol} is not on the watchlist.", 404)
        return {"status": "ok", "watchlist": store.watchlist()}

    # ------------------------------------------------------------ model

    @app.get("/api/model", tags=["status"])
    def model_info():
        b = bundle()
        if b is None:
            return JSONResponse({"status": "unavailable",
                                 "message": "Run `python main.py distress` first."}, 404)
        meta = b["meta"]
        return {"status": "ok", "model": meta["model_name"], "trained_at": meta["trained_at"],
                "training_rows": meta["training_rows"],
                "training_companies": meta["training_companies"],
                "training_years": meta.get("training_years"),
                "base_rate": meta.get("base_rate"),
                "evaluation": meta["evaluation"], "conclusions": meta.get("conclusions"),
                "global_importance": meta.get("global_importance"),
                "comparison": _model_comparison(),
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # ------------------------------------------------------------ pages

    @app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse,
                   include_in_schema=False)
    def page():
        return (APP_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(FAVICON, media_type="image/svg+xml",
                        headers={"Cache-Control": "max-age=86400"})

    @app.api_route("/test", methods=["GET", "HEAD"], response_class=HTMLResponse,
                   include_in_schema=False)
    def test_page():
        return TEST_PAGE.read_text(encoding="utf-8")

    app.mount("/static", StaticFiles(directory=APP_DIR), name="static")
    return app
