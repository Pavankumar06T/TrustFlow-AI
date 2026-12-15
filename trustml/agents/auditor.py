"""Methodology Auditor: deterministic evidence first, LLM interpretation second.

1. Run the statistical checks (audit/checks.py) -> findings with numeric evidence.
2. The LLM writes a diagnosis grounded in those findings.
3. Reflexion-style self-critique: the LLM reviews its own diagnosis against the evidence.
4. Guardrails: the LLM may lower a medium/high severity by one level with a reason; it can
   never create a finding, raise a severity or touch a critical finding. Every guardrail
   intervention is logged.
5. Trust-Adjusted Score leaderboard.
"""
from __future__ import annotations

from trustml.agents.common import agent_node, ask_llm_validated, compact_profile
from trustml.audit import AuditData, leaderboard, pick_best, run_checks
from trustml.audit.checks import SEVERITY_ORDER
from trustml.config import SEVERITY_WEIGHTS
from trustml.context import RunContext
from trustml.ml.splits import make_cv

ROUTES = ["profiler", "feature_engineering", "model_selector", "training", "human"]

DIAGNOSE_SYSTEM = (
    "You are the Methodology Auditor of an AutoML system. You receive findings produced by "
    "deterministic statistical checks (each with an id, severity and numeric evidence). Explain the "
    "likely root causes and which agent should fix them. Rules: cite findings only by their id; never "
    "invent evidence or findings; you may propose lowering the severity of a medium/high finding by ONE "
    "level only if the evidence supports it (e.g. drift expected under a time split); you can never "
    "change a critical finding. Allowed routes: " + ", ".join(ROUTES) + ". Output JSON: "
    "{\"summary\": str, \"root_causes\": [{\"finding_ids\": [str], \"explanation\": str, \"route\": str}], "
    "\"severity_adjustments\": [{\"finding_id\": str, \"new_severity\": str, \"justification\": str}], "
    "\"confidence\": number}"
)

CRITIQUE_SYSTEM = (
    "You are reviewing a Methodology Auditor's diagnosis (Reflexion-style self-critique). Check every "
    "claim against the numeric evidence: Is each root cause supported by the cited finding ids? Is any "
    "critical or high finding ignored? Is any severity adjustment unjustified? Return the corrected "
    "diagnosis in the same schema plus a list of issues you fixed. Output JSON: {\"issues\": [str], "
    "\"summary\": str, \"root_causes\": [...], \"severity_adjustments\": [...], \"confidence\": number}"
)


def _brief(f: dict) -> dict:
    ev = {k: v for k, v in f["evidence"].items() if not isinstance(v, (dict, list)) or k in ("columns",)}
    return {"id": f["id"], "check": f["check"], "severity": f["severity"], "columns": f["columns"],
            "message": f["message"], "evidence": ev, "route": f["route"]}


def rule_diagnosis(findings: list[dict], source: str = "rules") -> dict:
    active = [f for f in findings if f["severity"] in ("medium", "high", "critical")]
    active.sort(key=lambda f: -SEVERITY_ORDER.index(f["severity"]))
    if not active:
        return {"summary": "All methodology checks passed; no corrective action needed.",
                "root_causes": [], "severity_adjustments": [], "confidence": 1.0, "source": source}
    causes = [{"finding_ids": [f["id"]], "explanation": f["message"], "route": f["route"]} for f in active]
    crit = sum(f["severity"] == "critical" for f in active)
    summary = (f"{len(active)} methodology issue(s) found ({crit} critical). "
               + " ".join(f"[{f['id']}] {f['title']}: {f['severity']}." for f in active))
    return {"summary": summary, "root_causes": causes, "severity_adjustments": [], "confidence": 1.0,
            "source": source}


def _validate(diag: dict, findings: list[dict]) -> tuple[dict, list[str]]:
    """Apply the guardrails. Returns (diagnosis, notes describing every intervention)."""
    by_id = {f["id"]: f for f in findings}
    notes: list[str] = []
    causes = []
    for c in diag.get("root_causes") or []:
        if not isinstance(c, dict):
            continue
        cited = c.get("finding_ids", []) or []
        ids = [i for i in cited if i in by_id]
        if len(ids) < len(cited):
            notes.append(f"dropped citations of unknown findings {[i for i in cited if i not in by_id]}")
        if not ids:
            continue
        route = c.get("route") if c.get("route") in ROUTES else by_id[ids[0]]["route"]
        causes.append({"finding_ids": ids, "explanation": str(c.get("explanation", ""))[:600], "route": route})
    adjustments = []
    for a in diag.get("severity_adjustments") or []:
        if not isinstance(a, dict):
            continue
        f = by_id.get(a.get("finding_id"))
        new = a.get("new_severity")
        if f is None or new not in SEVERITY_ORDER:
            notes.append(f"rejected adjustment {a.get('finding_id')} -> {new}: unknown finding or severity")
            continue
        if f["severity"] not in ("medium", "high") or SEVERITY_ORDER.index(new) != SEVERITY_ORDER.index(f["severity"]) - 1:
            notes.append(f"rejected adjustment {f['id']} {f['severity']} -> {new}: only medium/high may be "
                         f"lowered, by exactly one level")
            continue
        adjustments.append({"finding_id": f["id"], "old_severity": f["severity"], "new_severity": new,
                            "justification": str(a.get("justification", ""))[:400]})
    covered = {i for c in causes for i in c["finding_ids"]}
    for f in findings:
        if f["severity"] in ("high", "critical") and f["id"] not in covered:
            notes.append(f"added {f['id']} ({f['severity']}) which the LLM left out")
            causes.append({"finding_ids": [f["id"]], "explanation": f["message"], "route": f["route"]})
    try:
        conf = float(diag.get("confidence", 0.5))
    except (TypeError, ValueError):
        conf = 0.5
    return ({"summary": str(diag.get("summary", ""))[:1200], "root_causes": causes,
             "severity_adjustments": adjustments, "confidence": max(0.0, min(1.0, conf))}, notes)


def _has_summary(resp: dict):
    if not isinstance(resp.get("summary"), str) or not resp["summary"].strip():
        return None, "the answer has no 'summary' text"
    return resp, None


def diagnose(ctx: RunContext, state: dict, findings: list[dict]) -> dict:
    briefs = [_brief(f) for f in findings if f["severity"] != "none"]
    if not briefs:
        return rule_diagnosis(findings, source="nothing flagged")
    payload = {"task": state["task"], "metric": state["metric"], "plan": {k: state["plan"].get(k) for k in
               ("split", "group_col", "time_col", "drop_columns", "dedupe", "reg_level")},
               "profile": compact_profile(state["profile"], max_cols=25), "findings": briefs}
    draft, _ = ask_llm_validated(ctx, DIAGNOSE_SYSTEM, payload, agent="auditor", validate=_has_summary)
    if draft is None:
        # rule-based branch: only reachable with use_llm=False
        return rule_diagnosis(findings)
    draft_v, notes = _validate(draft, findings)
    for n in notes:
        ctx.log("auditor", "Guardrail on LLM diagnosis", n, level="warning", llm=True)
    ctx.log("auditor", "LLM diagnosis (draft)", draft_v["summary"][:500],
            {"root_causes": draft_v["root_causes"]}, llm=True)
    critique, _ = ask_llm_validated(ctx, CRITIQUE_SYSTEM, {**payload, "draft_diagnosis": draft_v},
                                    agent="auditor", validate=_has_summary)
    final, notes = _validate(critique, findings)
    for n in notes:
        ctx.log("auditor", "Guardrail on LLM self-critique", n, level="warning", llm=True)
    final["critique"] = [str(i)[:300] for i in (critique.get("issues") or [])][:8]
    ctx.log("auditor", "Self-critique (Reflexion)",
            "; ".join(final["critique"]) or "Draft diagnosis confirmed against the evidence.",
            {"issues": final["critique"]}, llm=True)
    final["source"] = "llm"
    return final


def apply_adjustments(findings: list[dict], adjustments: list[dict]) -> list[dict]:
    by_id = {a["finding_id"]: a for a in adjustments}
    out = []
    for f in findings:
        a = by_id.get(f["id"])
        if a:
            f = {**f, "severity": a["new_severity"], "weight": SEVERITY_WEIGHTS[a["new_severity"]],
                 "adjusted": a}
            if a["new_severity"] not in ("medium", "high", "critical"):
                f["route"], f["action"] = None, None
                f["status"] = "pass" if a["new_severity"] == "none" else f.get("status", "flag")
        out.append(f)
    return out


@agent_node("auditor")
def auditor_node(state: dict, ctx: RunContext) -> dict:
    cfg = ctx.config
    results = state["results"]
    if not cfg.use_auditor:
        lb = leaderboard(results, [], cfg.lam)
        ctx.log("auditor", "Auditor disabled (ablation)", "Models are ranked by CV score only.", level="warning")
        return {"findings": [], "leaderboard": lb, "best_model": pick_best(lb),
                "diagnosis": {"summary": "Auditor disabled.", "root_causes": [], "source": "disabled"}}

    plan = state["plan"]
    d = AuditData(
        X_train=ctx.X_train, y_train=ctx.y_train, X_test=ctx.X_test, y_test=ctx.y_test,
        groups_train=ctx.groups_train, task=state["task"], metric=state["metric"],
        spec=state["feature_spec"], plan=plan, profile=state["profile"], results=results,
        pipelines=ctx.pipelines,
        cv=make_cv(plan, state["task"], cfg.cv_folds, cfg.seed, ctx.y_train, ctx.groups_train),
        config=cfg,
    )

    def on_check(name: str, res: list[dict]) -> None:
        ctx.check_cancel()  # raised outside the per-check handling, so it stops the audit
        if not res:
            return
        worst = max(res, key=lambda f: SEVERITY_ORDER.index(f["severity"]))
        if worst.get("status") == "not_applicable":
            ctx.log("auditor", f"{worst['title']}: not applicable", worst["message"], level="info")
            return
        level = {"none": "success", "low": "info", "medium": "warning", "high": "error", "critical": "error"}[worst["severity"]]
        if worst.get("status") == "error":
            level = "error"
        result = ("check failed" if worst.get("status") == "error" else
                  "pass" if worst["severity"] == "none" else f"{worst['severity']} finding")
        ctx.log("auditor", f"{worst['title']}: {result}", worst["message"],
                {"findings": [{"severity": f["severity"], "columns": f["columns"], **f["evidence"]} for f in res][:5]},
                level=level)

    findings = run_checks(d, on_check)
    diag = diagnose(ctx, state, findings)
    if diag.get("severity_adjustments"):
        findings = apply_adjustments(findings, diag["severity_adjustments"])
        ctx.log("auditor", "Severity adjusted by LLM (validated)",
                "; ".join(f"{a['finding_id']}: {a['old_severity']}->{a['new_severity']} ({a['justification']})"
                          for a in diag["severity_adjustments"]), llm=True)
    lb = leaderboard(results, findings, cfg.lam)
    best = pick_best(lb)
    counts = {s: sum(f["severity"] == s for f in findings) for s in ("critical", "high", "medium", "low")}
    best_row = next((r for r in lb if r["model"] == best), None)
    ctx.log("auditor", "Audit complete",
            diag["summary"][:600] if diag.get("summary") else "Audit complete.",
            {"severity_counts": counts, "best_model": best,
             "best_tas": best_row["tas"] if best_row else None,
             "rejected_models": [r["model"] for r in lb if r["rejected"]]},
            level="error" if counts["critical"] else "warning" if counts["high"] or counts["medium"] else "success")
    trail = list(state.get("audit_log") or []) + [{
        "iteration": state.get("iteration", 0),
        "findings": [{"id": f["id"], "check": f["check"], "severity": f["severity"], "columns": f["columns"],
                      "scope": f["scope"], "model": f.get("model"), "status": f.get("status")} for f in findings],
        "best_model": best, "best_tas": best_row["tas"] if best_row else None,
    }]
    return {"findings": findings, "leaderboard": lb, "best_model": best, "diagnosis": diag, "audit_log": trail}
