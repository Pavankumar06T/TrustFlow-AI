"""Execute pipeline runs: synchronously (benchmark / CLI) or in background threads (API),
with human-in-the-loop interrupts and resume."""
from __future__ import annotations

import json
import math
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from trustml.config import RunConfig, get_settings
from trustml.context import create_context, drop_context
from trustml.errors import PreflightError, SandboxError
from trustml.graph import build_graph

STATE_KEYS = ["target", "task", "metric", "profile", "plan", "feature_spec", "candidates", "results",
              "findings", "diagnosis", "audit_log", "leaderboard", "best_model", "iteration", "history", "status",
              "approval", "final", "artifacts"]


def clean(obj: Any) -> Any:
    """JSON-safe copy (NaN/inf -> None, numpy -> python)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return clean(obj.item())
        except (ValueError, TypeError):
            return str(obj)
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def preflight(config: RunConfig) -> list[str]:
    """Everything that would make this run fail, checked before any work starts."""
    from trustml.llm import LLMClient
    from trustml.sandbox import get_sandbox

    problems = []
    if config.use_llm and not LLMClient(enabled=True).available:
        problems.append("No LLM provider has an API key: add one on the Settings page.")
    if config.verify_code:
        try:
            get_sandbox()
        except SandboxError as exc:
            problems.append(str(exc))
    return problems


class PipelineRun:
    def __init__(self, target: str, config: RunConfig, df: pd.DataFrame | None = None,
                 source_path: Path | None = None, dataset_name: str = "dataset", run_id: str | None = None):
        problems = preflight(config)
        if problems:
            raise PreflightError(" ".join(problems))
        self.run_id = run_id or new_run_id()
        self.config = config
        self.error_info: dict | None = None
        self.ctx = create_context(self.run_id, config, df=df, source_path=source_path)
        self.graph = build_graph(InMemorySaver())
        self.cfg = {"configurable": {"thread_id": self.run_id}, "recursion_limit": 300}
        self.status = "queued"
        self.error: str | None = None
        self.pending: dict | None = None
        self.meta = {"dataset": dataset_name, "target": target,
                     "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self.target = target
        self.finished_at: float | None = None
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ execution
    def _drive(self, inp) -> None:
        self.status = "running"
        self.persist()  # so a run killed by a server restart still shows up as "interrupted"
        try:
            for _ in self.graph.stream(inp, self.cfg, stream_mode="updates"):
                pass
            snap = self.graph.get_state(self.cfg)
            if snap.next:
                intr = [i.value for t in snap.tasks for i in (t.interrupts or [])]
                self.pending = intr[0] if intr else {"question": "Approval required"}
                self.status = "awaiting_approval"
                self.ctx.set_agent("human_gate")
            else:
                self.status = "finished"
                self.ctx.set_agent(None)
                self.finished_at = time.time()
                self._release_data()
        except Exception as exc:  # noqa: BLE001
            if self.ctx.cancelled:  # RunCancelled (possibly wrapped by LangGraph)
                self._mark_cancelled()
            else:
                self.status = "error"
                self.error = f"{type(exc).__name__}: {exc}"
                self.error_info = {"agent": self.ctx.current_agent, "component": getattr(exc, "component", None),
                                   "type": type(exc).__name__, "message": str(exc)}
                self.ctx.log(self.ctx.current_agent or "orchestrator", "Run failed", self.error,
                             {"traceback": traceback.format_exc()[-3000:]}, level="error")
                self.ctx.set_agent(None)
        finally:
            self.persist()

    def _mark_cancelled(self) -> None:
        self.status = "cancelled"
        self.pending = None
        self.finished_at = time.time()
        self.ctx.log("orchestrator", "Run stopped by user", "Stopped from the UI; no model was produced.",
                     level="warning")
        self.ctx.set_agent(None)
        self._release_data()

    def cancel(self) -> None:
        """Ask the agents to stop at the next safe point (between agents, checks or Optuna trials)."""
        with self.lock:
            if self.status in ("finished", "error", "cancelled") or self.ctx.cancelled:
                return
            self.ctx.log("orchestrator", "Stop requested", "The user pressed Stop; the agents halt at the next "
                         "safe point.", level="warning")
            self.ctx.cancel_event.set()
            if self.status == "awaiting_approval":  # no thread is running: stop right away
                self._mark_cancelled()
                self.persist()

    def _release_data(self) -> None:
        """Free DataFrames and fitted models once the run is done (artifacts are on disk)."""
        c = self.ctx
        c.df_raw = c.X_train = c.y_train = c.X_test = c.y_test = c.groups_train = None
        c.pipelines, c.final_pipeline = {}, None

    def start(self) -> None:
        self._drive({"run_id": self.run_id, "target": self.target})

    def resume(self, approved: bool, note: str = "", check: bool = True) -> None:
        if check and self.status != "awaiting_approval":
            raise RuntimeError("Run is not waiting for approval.")
        self.pending = None
        self._drive(Command(resume={"approved": approved, "note": note or "decided in the UI"}))

    # ------------------------------------------------------------------ views
    def values(self) -> dict:
        try:
            return self.graph.get_state(self.cfg).values or {}
        except Exception:  # noqa: BLE001
            return {}

    def snapshot(self, events_after: int = 0) -> dict:
        v = self.values()
        return clean({
            "run_id": self.run_id,
            "status": self.status,
            "error": self.error,
            "error_info": self.error_info,
            "meta": self.meta,
            "config": self.config.model_dump(),
            "current_agent": self.ctx.current_agent,
            "pending_approval": self.pending,
            "state": {k: v.get(k) for k in STATE_KEYS},
            "events": self.ctx.events[events_after:],
            "n_events": len(self.ctx.events),
            "llm_usage": self.ctx.llm.usage.as_dict() if self.ctx.llm else {},
            "elapsed": round((self.finished_at or time.time()) - self.ctx.started, 1),
        })

    def persist(self) -> None:
        try:
            path = self.ctx.out_dir / "snapshot.json"
            path.write_text(json.dumps(self.snapshot()), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


def run_pipeline(data: pd.DataFrame | str | Path, target: str, config: RunConfig | None = None,
                 dataset_name: str = "dataset", run_id: str | None = None, keep_context: bool = False) -> dict:
    """Run the full pipeline synchronously and return the final snapshot."""
    config = config or RunConfig(hitl="auto")
    if config.hitl == "interactive":
        config = config.model_copy(update={"hitl": "auto"})
    if isinstance(data, pd.DataFrame):
        run = PipelineRun(target, config, df=data, dataset_name=dataset_name, run_id=run_id)
    else:
        run = PipelineRun(target, config, source_path=Path(data), dataset_name=dataset_name or Path(data).stem,
                          run_id=run_id)
    run.start()
    snap = run.snapshot()
    if not keep_context:
        drop_context(run.run_id)
    return snap


class RunManager:
    """Background runs for the API server."""

    def __init__(self):
        self.runs: dict[str, PipelineRun] = {}
        self.lock = threading.Lock()

    def start(self, source_path: Path, target: str, config: RunConfig, dataset_name: str) -> str:
        run = PipelineRun(target, config, source_path=source_path, dataset_name=dataset_name)
        with self.lock:
            self.runs[run.run_id] = run
        threading.Thread(target=run.start, daemon=True, name=f"run-{run.run_id}").start()
        return run.run_id

    def resume(self, run_id: str, approved: bool, note: str = "") -> None:
        run = self.runs[run_id]
        with self.lock:
            if run.status != "awaiting_approval":
                raise RuntimeError("Run is not waiting for approval.")
            run.status = "running"  # set before the thread starts so a double click cannot resume twice
        threading.Thread(target=run.resume, args=(approved, note, False), daemon=True).start()

    def cancel(self, run_id: str) -> None:
        run = self.runs[run_id]
        run.cancel()

    def get(self, run_id: str) -> PipelineRun | None:
        return self.runs.get(run_id)

    def snapshot(self, run_id: str, events_after: int = 0) -> dict | None:
        run = self.runs.get(run_id)
        if run:
            return run.snapshot(events_after)
        path = get_settings().runs_dir / run_id / "snapshot.json"
        if path.exists():
            snap = json.loads(path.read_text(encoding="utf-8"))
            snap["events"] = snap.get("events", [])[events_after:]
            if snap.get("status") in ("running", "queued", "awaiting_approval"):
                snap["status"] = "interrupted"
            return snap
        return None

    def list(self) -> list[dict]:
        items: dict[str, dict] = {}
        runs_dir = get_settings().runs_dir
        if runs_dir.exists():
            for p in runs_dir.glob("*/snapshot.json"):
                try:
                    s = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                items[s["run_id"]] = _summary(s, interrupted=s.get("status") in ("running", "queued", "awaiting_approval"))
        for rid, run in self.runs.items():
            items[rid] = _summary(run.snapshot(events_after=10**9))
        return sorted(items.values(), key=lambda s: s["created"] or "", reverse=True)


def _summary(s: dict, interrupted: bool = False) -> dict:
    final = (s.get("state") or {}).get("final") or {}
    return {"run_id": s["run_id"], "status": "interrupted" if interrupted else s["status"],
            "dataset": s["meta"].get("dataset"), "target": s["meta"].get("target"),
            "created": s["meta"].get("created"), "task": (s.get("state") or {}).get("task"),
            "best_model": final.get("model_label"), "tas": final.get("tas"),
            "outcome": final.get("status")}
