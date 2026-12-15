"""Markdown audit report and model card, built only from logged facts."""
from __future__ import annotations

import math
from datetime import datetime, timezone

SEV_ICON = {"critical": "⛔", "high": "🔴", "medium": "🟠", "low": "🔵", "none": "✅"}


def _f(v, nd=4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def _table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in r) + " |" for r in rows]
    return "\n".join(out)


def audit_report(state: dict, final: dict, events: list[dict]) -> str:
    findings = state.get("findings") or []
    lb = state.get("leaderboard") or []
    diag = state.get("diagnosis") or {}
    lines = [
        f"# Methodology Audit Report",
        f"_Run `{state['run_id']}` · target `{state['target']}` · task **{state['task']}** · "
        f"metric **{state['metric']}** · generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}_",
        "",
        f"**Outcome:** {final.get('status_text', final.get('status'))}",
        "",
        "## Summary",
        diag.get("summary") or "—",
        "",
        "## Findings (final iteration)",
        _table(["", "ID", "Check", "Severity", "Columns", "Evidence"],
               [[SEV_ICON[f["severity"]], f["id"], f["title"], f["severity"], ", ".join(f["columns"]) or "—",
                 f["message"]] for f in findings]) if findings else "_Auditor disabled._",
        "",
    ]
    if diag.get("critique"):
        lines += ["### Self-critique (Reflexion)", *[f"- {c}" for c in diag["critique"]], ""]
    hist = state.get("history") or []
    if hist:
        lines += ["## Iterations",
                  _table(["Iteration", "Top CV (raw)", "Best trusted model", "CV", "TAS", "Critical", "High", "Medium",
                          "Split", "Dropped columns", "Dedupe"],
                         [[h["iteration"] + 1, _f(h.get("top_cv")), h["best_model"] or "— (all rejected)",
                           _f(h["best_cv"]), _f(h["best_tas"]),
                           h["severity_counts"]["critical"], h["severity_counts"]["high"], h["severity_counts"]["medium"],
                           h["plan"].get("split"), ", ".join(h["plan"].get("drop_columns") or []) or "—",
                           h["plan"].get("dedupe")] for h in hist]), ""]
    if lb:
        lines += ["## Trust-Adjusted leaderboard",
                  "TAS = CV score − λ · Σ severity weights. A critical finding rejects the model.", "",
                  _table(["Rank", "Model", "CV", "Penalty", "TAS", "Status"],
                         [[r["rank"], r["label"], _f(r["cv_mean"]), _f(r["penalty"], 3), _f(r["tas"]),
                           "rejected (" + ", ".join(r["rejected_by"]) + ")" if r["rejected"] else "accepted"]
                          for r in lb]), ""]
    replans = [e for e in events if e["agent"] == "orchestrator" and e["action"].startswith("Decision")]
    if replans:
        lines += ["## Orchestrator decisions", *[f"- **{e['action']}** — {e['reason']}" for e in replans], ""]
    return "\n".join(lines)


def model_card(state: dict, final: dict, shap: dict | None, summary: dict) -> str:
    prof = state["profile"]
    spec = state.get("feature_spec") or {}
    hold = final.get("holdout") or {}
    lines = [
        f"# Model Card — {final.get('model_label') or 'no model selected'}",
        "",
        "## Model details",
        f"- **Status:** {final.get('status_text')}",
        f"- **Algorithm:** {final.get('model_label') or '—'}",
        f"- **Task:** {state['task']} · target `{state['target']}`",
        f"- **Hyperparameters:** `{final.get('params') or {}}`",
        f"- **Produced by:** TrustML multi-agent pipeline, {len(state.get('history') or [])} audit iteration(s)",
        "",
        "## Executive summary",
        summary.get("executive_summary", "—"),
        "",
        "## Intended use",
        f"Predict `{state['target']}` for new rows with the same columns as the training data. "
        "Not validated for populations or time periods outside the training data.",
        "",
        "## Training data",
        f"- Rows: {prof['n_rows']} (train {final.get('n_train', '—')}, holdout {final.get('n_test', '—')})",
        f"- Features used: {sum(len(spec.get(k, [])) for k in ('numeric', 'categorical', 'high_card', 'datetime'))}"
        f" (+{len(spec.get('engineered', []))} engineered)",
        f"- Validation: {state['plan'].get('split')} split"
        + (f" on `{state['plan'].get('group_col') or state['plan'].get('time_col')}`"
           if state['plan'].get('split') in ('group', 'time') else ""),
        f"- Removed columns: " + (", ".join(f"`{c}` ({r})" for c, r in (spec.get("dropped") or {}).items()) or "none"),
        "",
        "## Evaluation",
        _table(["Metric", "Value"], [["CV " + state["metric"], _f(final.get("cv_score"))],
                                     ["Trust-Adjusted Score", _f(final.get("tas"))]]
               + [[k, _f(v)] for k, v in hold.items() if isinstance(v, float)]),
        "",
        "## Audit status",
        f"{final.get('audit_status', '—')}",
        "",
    ]
    if shap and shap.get("columns"):
        lines += ["## Most influential columns (mean |SHAP|)",
                  _table(["Column", "Importance"], [[c, _f(v)] for c, v in list(shap["columns"].items())[:10]]), ""]
    lims = summary.get("limitations") or []
    lines += ["## Limitations", *([f"- {l}" for l in lims] or ["- Performance estimated on a single holdout split."]), ""]
    rep = final.get("reproducibility") or {}
    lines += ["## Reproducibility",
              f"- Script: `train_pipeline.py` (standalone; embeds the exact preprocessing code)",
              f"- Verified in sandbox: {rep.get('status', 'not run')}"
              + (f" (backend {rep.get('backend')}, script score {_f(rep.get('script_score'))} vs run "
                 f"{_f(rep.get('run_score'))})" if rep.get("script_score") is not None else ""), ""]
    return "\n".join(lines)
