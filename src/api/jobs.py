"""Background research jobs with per-agent progress.

A full research run takes 10-40 s (financial statements, prices and news are
downloaded). The web app starts a job, then polls it; each step (resolve, the
three agents, manager) is marked done as its LangGraph node finishes.

Jobs live in memory only (the finished report is saved in the Store). A
second request for the same company while a job is still running returns
the running job instead of starting another one.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

STEPS = ("resolve", "quantitative_risk", "market", "news", "manager")
AGENT_STEPS = ("quantitative_risk", "market", "news")
KEEP_FINISHED = 100
log = logging.getLogger(__name__)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobManager:
    def __init__(self, run_research, save_report, workers=2):
        """run_research(company, on_step) -> report; save_report(report) -> id."""
        self._run_research = run_research
        self._save_report = save_report
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="research")
        self._jobs = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(company):
        return " ".join(str(company or "").split()).upper()

    def submit(self, company):
        key = self._key(company)
        with self._lock:
            for job in self._jobs.values():
                if job["key"] == key and job["status"] in ("queued", "running"):
                    return self._public(job)
            job = {
                "id": uuid.uuid4().hex[:12], "key": key, "input": " ".join(str(company).split()),
                "status": "queued", "created_at": _now(), "started": None, "finished_at": None,
                "seconds": None,
                "steps": {s: {"state": "pending", "status": None, "seconds": None} for s in STEPS},
                "symbol": None, "name": None, "report_id": None, "report": None, "error": None,
            }
            self._jobs[job["id"]] = job
            self._prune()
        self._executor.submit(self._run, job)
        return self._public(job)

    def get(self, job_id, include_report=True):
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else self._public(job, include_report)

    def _public(self, job, include_report=False):
        out = {k: v for k, v in job.items() if k not in ("key", "started", "report")}
        out["steps"] = {k: dict(v) for k, v in job["steps"].items()}
        if job["started"] is not None and job["seconds"] is None:
            out["elapsed"] = round(time.time() - job["started"], 1)
        else:
            out["elapsed"] = job["seconds"]
        if include_report:
            out["report"] = job["report"]
        return out

    def _prune(self):
        finished = sorted((j for j in self._jobs.values() if j["status"] in ("done", "error")),
                          key=lambda j: j["created_at"])
        for job in finished[:max(0, len(finished) - KEEP_FINISHED)]:
            self._jobs.pop(job["id"], None)

    def _step(self, job, node, update):
        with self._lock:
            steps = job["steps"]
            if node == "resolve":
                if update.get("error"):
                    steps["resolve"].update(state="error", status="error")
                    steps["manager"]["state"] = "running"
                    return
                steps["resolve"].update(state="done", status="ok")
                job["symbol"], job["name"] = update.get("symbol"), update.get("name")
                for agent in AGENT_STEPS:
                    steps[agent]["state"] = "running"
            elif node in AGENT_STEPS:
                agent = update.get(node) or {}
                steps[node].update(state="done", status=agent.get("status"),
                                   seconds=agent.get("seconds"))
                if all(steps[a]["state"] == "done" for a in AGENT_STEPS):
                    steps["manager"]["state"] = "running"
            elif node == "manager":
                steps["manager"].update(state="done", status="ok")

    def _run(self, job):
        with self._lock:
            job["status"], job["started"] = "running", time.time()
            job["steps"]["resolve"]["state"] = "running"
        try:
            report = self._run_research(job["input"], lambda n, u: self._step(job, n, u))
            report_id = self._save_report(report) if report else None
            with self._lock:
                job["report"], job["report_id"] = report, report_id
                if report and report.get("status") == "ok":
                    job["status"] = "done"
                    job["symbol"] = report["company"]["symbol"]
                    job["name"] = report["company"].get("name")
                else:
                    job["status"] = "error"
                    job["error"] = (report or {}).get("error") or {
                        "code": "internal_error", "message": "No report was produced.",
                        "candidates": []}
        except Exception as exc:  # keep the worker alive; report the failure
            log.error("research job %s failed: %s", job["id"], traceback.format_exc())
            with self._lock:
                job["status"] = "error"
                job["error"] = {"code": "internal_error",
                                "message": f"{type(exc).__name__}: {exc}", "candidates": []}
        finally:
            with self._lock:
                job["finished_at"] = _now()
                job["seconds"] = round(time.time() - job["started"], 1)
                for step in job["steps"].values():
                    if step["state"] in ("pending", "running"):
                        step["state"] = "skipped" if job["status"] == "error" else "done"

    def shutdown(self):
        self._executor.shutdown(wait=False, cancel_futures=True)
