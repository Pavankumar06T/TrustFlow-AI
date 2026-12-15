"""Helpers shared by the agents."""
from __future__ import annotations

import functools
import json
from typing import Any, Callable

from trustml.context import RunContext, get_context, jsonable
from trustml.errors import LLMError


def agent_node(name: str) -> Callable:
    """Wrap a node function `fn(state, ctx)` so it receives its RunContext and
    the UI knows which agent is active."""

    def deco(fn: Callable[[dict, RunContext], dict]) -> Callable[[dict], dict]:
        @functools.wraps(fn)
        def wrapper(state: dict) -> dict:
            ctx = get_context(state["run_id"])
            ctx.check_cancel()
            ctx.set_agent(name)
            return fn(state, ctx)

        wrapper.agent_name = name  # type: ignore[attr-defined]
        return wrapper

    return deco


def ask_llm(ctx: RunContext, system: str, payload: dict[str, Any], *, agent: str,
            max_tokens: int | None = None) -> dict | None:
    """Ask the LLM for a JSON decision.

    Raises LLMError when the LLM is not configured or every provider fails.
    Returns None only when this run explicitly switched the LLM off (use_llm=False, the
    deterministic ablation used by the benchmark); the caller then runs its rule-based branch.
    """
    if not ctx.config.use_llm:
        return None
    try:
        out = ctx.llm.complete_json(system, json.dumps(jsonable(payload), indent=1)[:24000], max_tokens=max_tokens)
    except LLMError as exc:
        ctx.log(agent, "LLM call failed", str(exc), level="error", llm=True)
        raise
    meta = ctx.llm.last_call or {}
    failed = meta.get("attempts") or []
    if failed:
        ctx.log(agent, "LLM failover", "; ".join(f"{a['provider']} ({a['model']}): {a['error']}" for a in failed)
                + f" -> answered by {meta.get('provider')} ({meta.get('model')})", level="warning", llm=True)
    return out


def ask_llm_validated(ctx: RunContext, system: str, payload: dict[str, Any], *, agent: str,
                      validate: Callable[[dict], tuple[Any, str | None]], max_tokens: int | None = None,
                      retries: int = 1) -> tuple[Any, dict | None]:
    """ask_llm + guardrail validation. `validate(resp)` returns (value, problem).
    An invalid answer is sent back to the LLM with the reason; if it is still invalid the
    run fails. Returns (value, raw_response); (None, None) only when use_llm=False."""
    resp = ask_llm(ctx, system, payload, agent=agent, max_tokens=max_tokens)
    if resp is None:
        return None, None
    value, problem = validate(resp)
    tries = 0
    while problem and tries < retries:
        tries += 1
        ctx.log(agent, "LLM answer rejected by guardrails", problem + " Asking again with the reason.",
                level="warning", llm=True)
        resp = ask_llm(ctx, system, {**payload, "your_previous_answer_was_rejected_because": problem},
                       agent=agent, max_tokens=max_tokens)
        value, problem = validate(resp)
    if problem:
        raise LLMError(f"{agent}: the LLM's answer failed validation twice: {problem}")
    return value, resp


def compact_profile(profile: dict, max_cols: int = 40) -> dict:
    cols = []
    for c in profile.get("columns", [])[:max_cols]:
        item = {"name": c["name"], "role": c["role"], "n_unique": c["n_unique"], "missing": c["missing"]}
        if "stats" in c:
            item["mean"] = round(c["stats"].get("mean", 0.0), 3)
        if "top_values" in c:
            item["top_values"] = list(c["top_values"])[:3]
        cols.append(item)
    keys = ["n_rows", "n_cols", "task", "n_classes", "class_balance", "minority_ratio", "duplicate_frac",
            "id_like", "datetime", "group_candidates", "time_candidates", "warnings"]
    return {**{k: profile.get(k) for k in keys if k in profile}, "columns": cols}


def fingerprint(action: dict) -> str:
    return json.dumps(action, sort_keys=True)
