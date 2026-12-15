"""Shared state of the agent graph.

The LangGraph state holds only JSON-serialisable data. DataFrames and fitted
pipelines live in the per-run `RunContext` (see context.py).
"""
from __future__ import annotations

from typing import Any, Literal, TypedDict

AgentName = Literal[
    "orchestrator",
    "profiler",
    "feature_engineering",
    "model_selector",
    "training",
    "auditor",
    "human_gate",
    "report",
]

# Order of the main chain; a replan re-runs everything from the routed agent onward.
PIPELINE_ORDER: list[str] = [
    "profiler",
    "feature_engineering",
    "model_selector",
    "training",
]


class Plan(TypedDict, total=False):
    split: Literal["stratified", "kfold", "group", "time"]
    group_col: str | None
    time_col: str | None
    drop_columns: list[str]
    dedupe: bool
    reg_level: int                 # -1 less regularisation, 0 default, +1/+2 more
    excluded_families: list[str]
    engineered: list[dict]         # safe feature recipes, see ml/preprocessing.py
    add_features: bool
    applied_actions: list[str]     # fingerprints of actions already applied


class PipelineState(TypedDict, total=False):
    run_id: str
    target: str
    task: str                      # binary | multiclass | regression
    metric: str                    # roc_auc | f1_macro | r2
    profile: dict[str, Any]
    plan: Plan
    feature_spec: dict[str, Any]
    candidates: list[dict[str, Any]]
    results: list[dict[str, Any]]
    findings: list[dict[str, Any]]
    diagnosis: dict[str, Any]
    audit_log: list[dict[str, Any]]   # compact findings of every audit iteration
    leaderboard: list[dict[str, Any]]
    best_model: str | None
    iteration: int
    history: list[dict[str, Any]]
    next_step: str
    status: str
    approval: dict[str, Any] | None
    override_accepted: bool
    final: dict[str, Any]
    artifacts: dict[str, str]
    error: str | None


def default_plan(task: str) -> Plan:
    return Plan(
        split="stratified" if task in ("binary", "multiclass") else "kfold",
        group_col=None,
        time_col=None,
        drop_columns=[],
        dedupe=False,
        reg_level=0,
        excluded_families=[],
        engineered=[],
        add_features=False,
        applied_actions=[],
    )
