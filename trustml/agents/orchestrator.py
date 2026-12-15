"""Orchestrator: plans the run, routes on the Auditor's diagnosis, applies corrective
actions to the plan, enforces the iteration budget / stopping rule and asks a human
when an action is risky or a critical problem cannot be fixed.

The LLM reasons over the state (ReAct-style: thought -> decision); deterministic rules
define which decisions are valid, and the LLM can only choose among those.
"""
from __future__ import annotations

import copy

from langgraph.types import interrupt

from trustml.agents.common import agent_node, ask_llm_validated, fingerprint
from trustml.audit.checks import SEVERITY_ORDER
from trustml.context import RunContext
from trustml.state import PIPELINE_ORDER

ACTIONABLE = {"drop_columns", "dedupe", "set_split", "regularize", "add_features", "exclude_models"}

ROUTE_SYSTEM = (
    "You are the Orchestrator of a multi-agent AutoML system. After each audit you decide what to do "
    "next. Think step by step about the evidence, then decide. You may only act on the candidate "
    "findings listed (each already has a deterministic corrective action and a responsible agent). "
    "Critical findings MUST be acted on. You may skip medium findings if fixing them is unlikely to help. "
    "Output JSON: {\"thought\": str, \"act_on\": [finding ids], \"finish\": bool, \"reason\": str}"
)


@agent_node("orchestrator")
def orchestrator_init_node(state: dict, ctx: RunContext) -> dict:
    cfg = ctx.config
    providers = [f"{p[0]} ({p[2]})" for p in ctx.llm.providers()] if ctx.llm and ctx.llm.available else []
    ctx.log("orchestrator", "Created task graph",
            "Profiler -> Feature Engineering -> Model Selector -> Training & Tuning -> Methodology Auditor, "
            "with audit-driven replanning back to the responsible agent.",
            {"max_iterations": cfg.max_iterations, "lambda": cfg.lam, "min_improvement": cfg.min_improvement,
             "llm": providers if cfg.use_llm else "disabled for this run", "auditor": cfg.use_auditor,
             "replanning": cfg.use_replanning, "human_in_the_loop": cfg.hitl})
    if not cfg.use_llm:
        ctx.log("orchestrator", "LLM disabled for this run",
                "Explicit deterministic mode (ablation): every decision is made by rules, no LLM calls.",
                level="warning")
    return {"iteration": 0, "history": [], "status": "running", "approval": None, "override_accepted": False}


def apply_action(plan: dict, action: dict) -> dict:
    plan = copy.deepcopy(plan)
    t = action["type"]
    if t == "drop_columns":
        plan["drop_columns"] = sorted(set(plan.get("drop_columns", [])) | set(action["columns"]))
    elif t == "dedupe":
        plan["dedupe"] = True
    elif t == "set_split":
        plan["split"] = action["strategy"]
        if action["strategy"] == "group":
            plan["group_col"] = action.get("column")
        elif action["strategy"] == "time":
            plan["time_col"] = action.get("column")
    elif t == "regularize":
        plan["reg_level"] = max(-1, min(2, plan.get("reg_level", 0) + int(action.get("direction", 1))))
    elif t == "add_features":
        plan["add_features"] = True
    elif t == "exclude_models":
        plan["excluded_families"] = sorted(set(plan.get("excluded_families", [])) | set(action["families"]))
    plan.setdefault("applied_actions", []).append(fingerprint(action))
    return plan


def _route_of(f: dict) -> str:
    return f["route"] if f["route"] in PIPELINE_ORDER else "profiler"


def _candidates(state: dict) -> list[dict]:
    plan, findings = state["plan"], state["findings"]
    applied = set(plan.get("applied_actions", []))
    lb = state.get("leaderboard") or []
    top = state.get("best_model") or next((r["model"] for r in lb if r["model"] != "dummy"), None)
    out = []
    for f in findings:
        a = f.get("action")
        if f["severity"] not in ("medium", "high", "critical") or not a or a.get("type") not in ACTIONABLE:
            continue
        if f["scope"] == "model" and f.get("model") != top:
            continue
        if f["check"] == "fitting" and a["type"] == "regularize" and f["severity"] != "high":
            continue
        if fingerprint(a) in applied:
            continue
        out.append(f)
    out.sort(key=lambda f: (-SEVERITY_ORDER.index(f["severity"]), PIPELINE_ORDER.index(_route_of(f))))
    # at most one split change per iteration: keep the most severe / largest drop
    splits = [f for f in out if f["action"]["type"] == "set_split"]
    if len(splits) > 1:
        keep = max(splits, key=lambda f: (SEVERITY_ORDER.index(f["severity"]), f["evidence"].get("relative_drop", 0)))
        out = [f for f in out if f["action"]["type"] != "set_split" or f is keep]
    return out


def _dedupe_fraction(ctx: RunContext, plan: dict) -> float:
    from trustml.agents.profiler import dedupe_mask

    target = ctx.df_raw.columns.difference(ctx.X_train.columns)
    X = ctx.df_raw.drop(columns=list(target))
    feats = [c for c in X.columns if c not in plan.get("drop_columns", [])]
    return float(1.0 - dedupe_mask(X[feats]).mean())


@agent_node("orchestrator")
def router_node(state: dict, ctx: RunContext) -> dict:
    cfg = ctx.config
    it = state.get("iteration", 0)
    lb = state.get("leaderboard") or []
    best = state.get("best_model")
    best_row = next((r for r in lb if r["model"] == best), None)
    findings = state.get("findings") or []

    contenders = [r for r in lb if r["model"] != "dummy" and r.get("cv_mean") is not None]
    top = max(contenders, key=lambda r: r["cv_mean"]) if contenders else None
    entry = {"iteration": it, "best_model": best,
             "top_model": top["model"] if top else None,          # highest CV even if rejected
             "top_cv": top["cv_mean"] if top else None,
             "best_cv": best_row["cv_mean"] if best_row else None,
             "best_tas": best_row["tas"] if best_row else None,
             "severity_counts": {s: sum(f["severity"] == s for f in findings) for s in ("critical", "high", "medium", "low")},
             "rejected": [r["model"] for r in lb if r["rejected"]],
             "plan": {k: state["plan"].get(k) for k in ("split", "group_col", "time_col", "drop_columns", "dedupe", "reg_level")}}
    history = [h for h in (state.get("history") or []) if h["iteration"] != it] + [entry]
    prev = next((h for h in reversed(history[:-1]) if h.get("best_tas") is not None), None)

    def finish(reason: str, evidence: dict | None = None) -> dict:
        ctx.log("orchestrator", "Decision: finish", reason, evidence or {"best_model": best}, level="success" if best else "warning")
        return {"next_step": "report", "history": history}

    def ask_override(reason: str) -> dict:
        crit = [f["id"] + ": " + f["title"] for f in findings if f["severity"] == "critical"]
        req = {"kind": "override", "question": "Critical methodology problems remain and every model is rejected. "
               "Ship the best model anyway (flagged as untrusted) or stop without a model?",
               "reason": reason, "critical_findings": crit, "options": ["approve_override", "stop"]}
        ctx.log("orchestrator", "Human approval required", reason, {"critical_findings": crit}, level="warning")
        return {"next_step": "human_gate", "approval": req, "history": history}

    if not cfg.use_auditor:
        return finish("Auditor disabled (ablation): the model with the best CV score is selected.")
    if not cfg.use_replanning:
        return finish("Replanning disabled (ablation): the audit result is used for ranking only.")

    cands = _candidates(state)
    if not cands:
        if best is None:
            return ask_override("No corrective action left, but critical findings reject every model.")
        return finish("Audit passed: no actionable methodology problem remains.",
                      {"best_model": best, "tas": entry["best_tas"]})
    if it + 1 >= cfg.max_iterations:
        if best is None:
            return ask_override(f"Iteration budget ({cfg.max_iterations}) exhausted with critical findings.")
        return finish(f"Iteration budget ({cfg.max_iterations}) reached; keeping the best audited model.")
    serious = [f for f in cands if f["severity"] in ("high", "critical")]
    if (it > 0 and not serious and prev and entry["best_tas"] is not None
            and entry["best_tas"] - prev["best_tas"] < cfg.min_improvement):
        return finish(f"Stopping rule: TAS improved by {entry['best_tas'] - prev['best_tas']:+.4f} "
                      f"(< {cfg.min_improvement}) and only medium issues remain.")

    # ---- choose actions (LLM within rule-defined bounds)
    known = {f["id"] for f in cands}
    must = {f["id"] for f in cands if f["severity"] == "critical"}

    def validate(resp: dict):
        ids = resp.get("act_on") or []
        if not isinstance(ids, list):
            return None, "'act_on' must be a list of finding ids"
        finish_flag = bool(resp.get("finish"))
        chosen_ids = [i for i in ids if i in known]
        unknown = [i for i in ids if i not in known]
        if not finish_flag and not chosen_ids and not must:
            return None, f"decide either finish=true or act_on with ids from {sorted(known)}"
        return (chosen_ids, finish_flag, unknown), None

    val, resp = ask_llm_validated(ctx, ROUTE_SYSTEM, {
        "iteration": it, "max_iterations": cfg.max_iterations, "history": history,
        "candidate_findings": [{"id": f["id"], "check": f["check"], "severity": f["severity"],
                                "message": f["message"], "action": f["action"], "route": f["route"]} for f in cands],
        "diagnosis": (state.get("diagnosis") or {}).get("summary"),
    }, agent="orchestrator", validate=validate)
    if val is None:
        # rule-based branch: only reachable with use_llm=False
        selected = cands
    else:
        chosen_ids, finish_flag, unknown = val
        thought = str(resp.get("thought", ""))[:600]
        if unknown:
            ctx.log("orchestrator", "Guardrail: ignored unknown finding ids", f"{unknown} are not open findings.",
                    level="warning", llm=True)
        if finish_flag and not must and best is not None:
            ctx.log("orchestrator", "LLM reasoning", thought, {"decision": "finish"}, llm=True)
            return finish(str(resp.get("reason", "The LLM judged the remaining issues not worth fixing."))[:400])
        if finish_flag and must:
            ctx.log("orchestrator", "Guardrail: cannot finish with critical findings open",
                    f"The LLM wanted to stop, but {sorted(must)} are critical; acting on them.",
                    level="warning", llm=True)
        selected = [f for f in cands if f["id"] in chosen_ids or f["id"] in must]
        if not selected:
            return ask_override("The LLM chose no corrective action and no model passes the audit.")
        ctx.log("orchestrator", "LLM reasoning", thought, {"act_on": [f["id"] for f in selected]}, llm=True)

    # ---- risky action: dropping many rows needs approval
    plan = dict(state["plan"])
    if any(f["action"]["type"] == "dedupe" for f in selected) and not plan.get("dedupe_approved"):
        frac = _dedupe_fraction(ctx, plan)
        if frac > cfg.row_drop_approval:
            req = {"kind": "dedupe", "question": f"De-duplication would remove {frac:.1%} of all rows. Approve?",
                   "fraction": round(frac, 4), "options": ["approve", "reject"]}
            ctx.log("orchestrator", "Human approval required", req["question"], {"fraction": frac}, level="warning")
            return {"next_step": "human_gate", "approval": req, "history": history}

    for f in selected:
        plan = apply_action(plan, f["action"])
    routes = sorted({_route_of(f) for f in selected}, key=PIPELINE_ORDER.index)
    nxt = routes[0]
    ctx.log("orchestrator", f"Decision: replan -> {nxt.replace('_', ' ')}",
            "; ".join(f"[{f['id']}] {f['title']} ({f['severity']}) -> {f['action']['type']}"
                      + (f" {f['action'].get('columns') or f['action'].get('strategy') or ''}") for f in selected),
            {"iteration": it + 1, "routes": routes, "actions": [f["action"] for f in selected]}, level="warning")
    return {"plan": plan, "next_step": nxt, "iteration": it + 1, "history": history, "approval": None}


@agent_node("human_gate")
def human_gate_node(state: dict, ctx: RunContext) -> dict:
    req = state.get("approval") or {}
    cfg = ctx.config
    if cfg.hitl == "interactive":
        decision = interrupt(req)
    else:
        approve = {"auto_approve": True, "auto_reject": False, "auto": req.get("kind") == "dedupe"}[cfg.hitl]
        decision = {"approved": approve, "note": f"automatic policy '{cfg.hitl}'"}
    approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
    note = decision.get("note", "") if isinstance(decision, dict) else ""
    resolved = {**req, "resolved": True, "approved": approved, "note": note}
    ctx.log("human_gate", f"Human decision: {'approved' if approved else 'rejected'}",
            f"{req.get('question', '')} {note}".strip(), {"kind": req.get("kind")},
            level="success" if approved else "warning")
    if req.get("kind") == "dedupe":
        plan = dict(state["plan"])
        if approved:
            plan["dedupe_approved"] = True
        else:
            plan.setdefault("applied_actions", []).append(fingerprint({"type": "dedupe"}))
        return {"plan": plan, "approval": resolved, "next_step": "router"}
    if approved:
        return {"override_accepted": True, "approval": resolved, "next_step": "report", "status": "override"}
    return {"override_accepted": False, "approval": resolved, "next_step": "report", "status": "stopped"}
