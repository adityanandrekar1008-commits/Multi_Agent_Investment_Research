"""Saved reports and the watchlist (SQLite, one local file).

    data/app.db   (git-ignored; created on first use)

Tables
  reports    every successful analysis / research run: the full JSON payload
             plus a few headline numbers for lists and dashboard cards
  watchlist  companies the user follows

A new connection is opened per operation, so the store is safe to use from
FastAPI's worker threads and from the research-job threads.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = PROJECT_ROOT / "data" / "app.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,           -- 'research' | 'analysis'
    symbol      TEXT NOT NULL,
    name        TEXT,
    input       TEXT,
    created_at  TEXT NOT NULL,
    summary     TEXT NOT NULL,           -- JSON: headline numbers
    payload     TEXT NOT NULL            -- JSON: the full report
);
CREATE INDEX IF NOT EXISTS reports_symbol ON reports(symbol, kind, id);
CREATE TABLE IF NOT EXISTS watchlist (
    symbol    TEXT PRIMARY KEY,
    name      TEXT,
    added_at  TEXT NOT NULL
);
"""

KINDS = ("research", "analysis")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _get(d, *path):
    for key in path:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def headline(kind, payload):
    """Small set of numbers shown in lists and dashboard cards."""
    analysis = payload if kind == "analysis" else (payload.get("analysis") or {})
    ratios = _get(analysis, "metrics", "latest", "ratios") or {}
    changes = _get(analysis, "metrics", "latest", "changes") or {}
    flags = _get(analysis, "risk_flags", "summary") or {}
    out = {
        "net_income_margin": ratios.get("net_income_margin"),
        "debt_to_equity": ratios.get("debt_to_equity"),
        "revenue_change_yoy": changes.get("revenue_change_yoy"),
        "flags_triggered": flags.get("triggered"),
        "flags_evaluated": flags.get("evaluated"),
        "latest_period": _get(analysis, "metrics", "latest_period"),
        "currency": _get(analysis, "metrics", "currency"),
    }
    if kind == "research":
        agents = payload.get("agents") or {}
        market = _get(agents, "market", "data") or {}
        distress = _get(agents, "quantitative_risk", "data", "distress") or {}
        news = _get(agents, "news", "data") or {}
        findings = _get(payload, "manager", "key_findings") or []
        negative = [f for f in findings if f.get("direction") == "negative"]
        out.update({
            "attention_level": _get(payload, "manager", "attention_level"),
            "negative_findings": {sev: sum(f.get("severity") == sev for f in negative)
                                  for sev in ("high", "medium", "low")},
            "return_12m": market.get("return_12m"),
            "relative_return_12m": market.get("relative_return_12m"),
            "benchmark": market.get("benchmark"),
            "distress_percentile": distress.get("riskier_than_percent_of_training")
            if distress.get("status") == "available" else None,
            "news_sentiment": news.get("average_sentiment"),
            "relevant_articles": news.get("relevant_articles"),
        })
    return out


class Store:
    def __init__(self, path=None):
        self.path = Path(path or DEFAULT_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with closing(self._connect()) as db:
            db.executescript(SCHEMA)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def _run(self, sql, params=(), fetch=None):
        with self._lock, closing(self._connect()) as db:
            with db:
                cur = db.execute(sql, params)
                if fetch == "one":
                    return cur.fetchone()
                if fetch == "all":
                    return cur.fetchall()
                if fetch == "id":
                    return cur.lastrowid
                return cur.rowcount

    # ------------------------------------------------------------ reports

    def save_report(self, kind, payload):
        """Store a successful report; returns its id (None for error payloads)."""
        if kind not in KINDS:
            raise ValueError(f"unknown report kind: {kind}")
        if payload.get("status") != "ok" or not payload.get("company"):
            return None
        company = payload["company"]
        return self._run(
            "INSERT INTO reports (kind, symbol, name, input, created_at, summary, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (kind, company["symbol"], company.get("name"),
             _get(payload, "request", "input"), payload.get("generated_at") or _now(),
             json.dumps(headline(kind, payload), default=str),
             json.dumps(payload, default=str)), fetch="id")

    @staticmethod
    def _meta(row):
        return {"id": row["id"], "kind": row["kind"], "symbol": row["symbol"],
                "name": row["name"], "input": row["input"],
                "created_at": row["created_at"], "summary": json.loads(row["summary"])}

    def list_reports(self, symbol=None, kind=None, limit=50, offset=0):
        where, params = [], []
        if symbol:
            where.append("symbol = ?")
            params.append(symbol.upper())
        if kind:
            where.append("kind = ?")
            params.append(kind)
        sql = ("SELECT id, kind, symbol, name, input, created_at, summary FROM reports"
               + (" WHERE " + " AND ".join(where) if where else "")
               + " ORDER BY id DESC LIMIT ? OFFSET ?")
        rows = self._run(sql, (*params, int(limit), int(offset)), fetch="all")
        return [self._meta(r) for r in rows]

    def count_reports(self):
        return self._run("SELECT COUNT(*) AS n FROM reports", fetch="one")["n"]

    def get_report(self, report_id):
        row = self._run("SELECT * FROM reports WHERE id = ?", (int(report_id),), fetch="one")
        if row is None:
            return None
        return {**self._meta(row), "payload": json.loads(row["payload"])}

    def latest_report(self, symbol, kind="research"):
        row = self._run("SELECT id FROM reports WHERE symbol = ? AND kind = ? "
                        "ORDER BY id DESC LIMIT 1", (symbol.upper(), kind), fetch="one")
        return self.get_report(row["id"]) if row else None

    def delete_report(self, report_id):
        return self._run("DELETE FROM reports WHERE id = ?", (int(report_id),)) > 0

    # ------------------------------------------------------------ watchlist

    def watchlist(self):
        rows = self._run("SELECT symbol, name, added_at FROM watchlist ORDER BY added_at",
                         fetch="all")
        out = []
        for row in rows:
            latest = self.list_reports(symbol=row["symbol"], kind="research", limit=1)
            out.append({"symbol": row["symbol"], "name": row["name"],
                        "added_at": row["added_at"], "latest": latest[0] if latest else None})
        return out

    def add_to_watchlist(self, symbol, name=None):
        symbol = symbol.strip().upper()
        self._run("INSERT INTO watchlist (symbol, name, added_at) VALUES (?, ?, ?) "
                  "ON CONFLICT(symbol) DO UPDATE SET name = COALESCE(excluded.name, name)",
                  (symbol, name, _now()))
        return symbol

    def remove_from_watchlist(self, symbol):
        return self._run("DELETE FROM watchlist WHERE symbol = ?", (symbol.strip().upper(),)) > 0

    def in_watchlist(self, symbol):
        return self._run("SELECT 1 FROM watchlist WHERE symbol = ?",
                         (symbol.strip().upper(),), fetch="one") is not None
