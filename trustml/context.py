"""Per-run context: data, fitted objects, decision log, LLM client, tracker.

Agents receive the LangGraph state (JSON) plus this context (heavy objects).
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from trustml.config import RunConfig, get_settings
from trustml.llm import LLMClient
from trustml.tracking import Tracker


class RunCancelled(Exception):
    """Raised inside an agent when the user stops the run."""


@dataclass
class RunContext:
    run_id: str
    config: RunConfig
    out_dir: Path
    source_path: Path | None = None
    df_raw: pd.DataFrame | None = None

    # working data (set by the profiler from df_raw + plan)
    X_train: pd.DataFrame | None = None
    y_train: pd.Series | None = None
    X_test: pd.DataFrame | None = None
    y_test: pd.Series | None = None
    groups_train: pd.Series | None = None
    label_classes: list[Any] | None = None

    # fitted objects
    pipelines: dict[str, Any] = field(default_factory=dict)   # name -> unfitted best pipeline
    final_pipeline: Any = None

    llm: LLMClient | None = None
    tracker: Tracker | None = None
    events: list[dict] = field(default_factory=list)
    current_agent: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def check_cancel(self) -> None:
        """Raise RunCancelled if the user pressed Stop (called at safe points)."""
        if self.cancel_event.is_set():
            raise RunCancelled()
    started: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def log(self, agent: str, action: str, reason: str = "", evidence: dict | None = None,
            level: str = "info", llm: bool = False) -> dict:
        """Append an entry to the decision log (also the live event stream of the UI)."""
        entry = {
            "seq": len(self.events),
            "t": round(time.time() - self.started, 2),
            "agent": agent,
            "action": action,
            "reason": reason,
            "evidence": _jsonable(evidence or {}),
            "level": level,
            "llm": llm,
        }
        with self.lock:
            entry["seq"] = len(self.events)
            self.events.append(entry)
        return entry

    def set_agent(self, agent: str | None) -> None:
        self.current_agent = agent


def _jsonable(obj: Any) -> Any:
    try:
        return json.loads(json.dumps(obj, default=_default))
    except (TypeError, ValueError):
        return str(obj)


def _default(o: Any) -> Any:
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    return str(o)


jsonable = _jsonable

_CONTEXTS: dict[str, RunContext] = {}
_reg_lock = threading.Lock()


def create_context(run_id: str, config: RunConfig, df: pd.DataFrame | None = None,
                   source_path: Path | None = None) -> RunContext:
    out = get_settings().runs_dir / run_id
    out.mkdir(parents=True, exist_ok=True)
    ctx = RunContext(run_id=run_id, config=config, out_dir=out, source_path=source_path, df_raw=df)
    ctx.llm = LLMClient(enabled=config.use_llm)
    ctx.tracker = Tracker(run_id, enabled=config.track_mlflow)
    with _reg_lock:
        _CONTEXTS[run_id] = ctx
    return ctx


def get_context(run_id: str) -> RunContext:
    return _CONTEXTS[run_id]


def drop_context(run_id: str) -> None:
    with _reg_lock:
        _CONTEXTS.pop(run_id, None)
