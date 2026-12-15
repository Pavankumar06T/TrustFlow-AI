"""Report Writer: final model, holdout metrics, SHAP, audit report, model card,
decision log and a reproducible script verified in the sandbox."""
from __future__ import annotations

import json
import math
import re

import joblib
import pandas as pd
from sklearn.base import clone

from trustml.agents.common import agent_node, ask_llm_validated
from trustml.audit import pick_best
from trustml.context import RunContext, jsonable
from trustml.errors import ReportError
from trustml.ml.evaluate import holdout_metrics, permutation_scores, shap_importance
from trustml.ml.models import FAMILIES, display_label
from trustml.report.codegen import render_script
from trustml.report.documents import audit_report, model_card
from trustml.sandbox import get_sandbox

SUMMARY_SYSTEM = (
    "You are the Report Writer of an AutoML system. Write for a non-expert stakeholder using ONLY the "
    "facts given (do not invent numbers). Output JSON: {\"executive_summary\": str (4-6 sentences: what "
    "was built, how good it is, what the audit found and fixed, whether it can be trusted), "
    "\"limitations\": [str] (2-4 items)}"
)

STATUS_TEXT = {
    "completed": "Model accepted: passed the methodology audit.",
    "completed_warnings": "Model accepted with minor audit warnings.",
    "override": "UNTRUSTED: critical findings remain; shipped only by explicit human override.",
    "stopped": "Stopped at the approval gate: no model shipped (critical findings unresolved).",
    "no_trustworthy_model": "No trustworthy model: every candidate was rejected by the audit.",
    "unaudited": "Model selected by CV score only (audit disabled).",
    "below_baseline": "Not useful: under a valid validation scheme the best model does not beat the "
                      "dummy baseline. The features do not generalise to new cases.",
}


def _save_shap_png(shap: dict, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = list(shap["columns"].items())[:12][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(items) + 1.2), dpi=120)
    ax.barh([k for k, _ in items], [v for _, v in items], color="#257de0", height=0.6)
    ax.set_xlabel("mean |SHAP value|", color="#666666")
    ax.set_title("Most influential columns", loc="left", fontsize=11, color="#191919")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#666666", length=0)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


@agent_node("report")
def report_node(state: dict, ctx: RunContext) -> dict:
    cfg = ctx.config
    out = ctx.out_dir
    lb = state.get("leaderboard") or []
    best = state.get("best_model")
    status = state.get("status") or "completed"
    if status == "running":
        status = "completed"
    findings = state.get("findings") or []

    if best is None and state.get("override_accepted"):
        best = pick_best(lb, allow_rejected=True)
        status = "override"
    elif best is None and status != "stopped":
        status = "no_trustworthy_model"
    if not cfg.use_auditor and best is not None:
        status = "unaudited"
    elif status == "completed" and any(f["severity"] in ("medium", "high") for f in findings):
        status = "completed_warnings"

    row = next((r for r in lb if r["model"] == best), None)
    res = next((r for r in state.get("results") or [] if r["model"] == best), None)
    dummy = next((r for r in lb if r["model"] == "dummy"), None)
    if (row and dummy and status in ("completed", "completed_warnings")
            and math.isfinite(row["cv_mean"]) and math.isfinite(dummy["cv_mean"])
            and row["cv_mean"] <= dummy["cv_mean"]):
        status = "below_baseline"
    final: dict = {"status": status, "status_text": STATUS_TEXT.get(status, status), "best_model": best,
                   "model_label": display_label(best, state["task"]) if best else None, "metric": state["metric"],
                   "cv_score": row["cv_mean"] if row else None, "tas": row["tas"] if row else None,
                   "params": res["params"] if res else None,
                   "n_train": len(ctx.X_train), "n_test": len(ctx.X_test),
                   "iterations": len(state.get("history") or []),
                   "classes": [str(c) for c in ctx.label_classes] if ctx.label_classes else None,
                   "llm_usage": ctx.llm.usage.as_dict() if ctx.llm else {}}
    crit = [f for f in findings if f["severity"] == "critical"]
    final["audit_status"] = (
        "Auditor disabled (ablation)." if not cfg.use_auditor else
        f"{len(crit)} critical finding(s) unresolved." if crit else
        f"No critical findings; {sum(f['severity'] in ('high', 'medium') for f in findings)} medium/high warning(s)."
    )
    artifacts: dict[str, str] = {}
    shap = None

    if best is not None and best in ctx.pipelines:
        pipe = clone(ctx.pipelines[best])
        pipe.fit(ctx.X_train, ctx.y_train)
        ctx.final_pipeline = pipe
        hold = holdout_metrics(pipe, ctx.X_test, ctx.y_test, state["task"])
        final["holdout"] = hold
        final["holdout_score"] = hold.get(state["metric"])
        ctx.log("report", "Evaluated final model on the holdout set",
                f"{display_label(best, state['task'])}: holdout {state['metric']} = {_fmt(final['holdout_score'])} "
                f"(CV {_fmt(final['cv_score'])}).",
                {k: v for k, v in hold.items() if isinstance(v, float)})
        joblib.dump({"pipeline": pipe, "target": state["target"], "task": state["task"],
                     "classes": ctx.label_classes, "features": list(ctx.X_train.columns)}, out / "model.joblib")
        artifacts["model.joblib"] = str(out / "model.joblib")

        if cfg.explain:
            try:
                sample = ctx.X_test.sample(n=min(300, len(ctx.X_test)), random_state=cfg.seed)
                shap = shap_importance(pipe, sample, best, state["feature_spec"])
                final["permutation_importance"] = permutation_scores(pipe, ctx.X_test, ctx.y_test,
                                                                     state["metric"], cfg.seed)
                if shap:
                    final["shap"] = shap
                    _save_shap_png(shap, out / "shap_importance.png")
                    artifacts["shap_importance.png"] = str(out / "shap_importance.png")
                    ctx.log("report", "Computed SHAP explanations",
                            f"Top columns: {list(shap['columns'])[:5]}", {"top_columns": dict(list(shap["columns"].items())[:5])})
            except Exception as exc:  # noqa: BLE001
                ctx.log("report", "Explainability failed", f"{type(exc).__name__}: {exc}"[:400], level="error")
                raise ReportError(f"SHAP / permutation importance failed: {type(exc).__name__}: {exc}") from exc

        script = render_script(state, best, res["params"], cfg.seed, cfg.test_size, cfg.n_jobs)
        (out / "train_pipeline.py").write_text(script, encoding="utf-8")
        artifacts["train_pipeline.py"] = str(out / "train_pipeline.py")
        data_path = out / "dataset_used.csv"
        ctx.df_raw.to_csv(data_path, index=False)
        artifacts["dataset_used.csv"] = str(data_path)
        final["reproducibility"] = {"status": "not run"}
        if cfg.verify_code:
            final["reproducibility"] = _verify(ctx, script, data_path, final.get("holdout_score"))

    summary = _summary(ctx, state, final)
    final["executive_summary"] = summary.get("executive_summary")
    final["limitations"] = summary.get("limitations")

    (out / "audit_report.md").write_text(audit_report(state, final, ctx.events), encoding="utf-8")
    (out / "model_card.md").write_text(model_card(state, final, shap, summary), encoding="utf-8")
    pd.DataFrame(lb).to_csv(out / "leaderboard.csv", index=False)
    artifacts.update({"audit_report.md": str(out / "audit_report.md"), "model_card.md": str(out / "model_card.md"),
                      "leaderboard.csv": str(out / "leaderboard.csv")})
    if ctx.tracker:
        ctx.tracker.log_final({"cv_score": final.get("cv_score"), "tas": final.get("tas"),
                               "holdout_score": final.get("holdout_score"), "iterations": final["iterations"]},
                              {"status": status, "best_model": best, "task": state["task"]})
    ctx.log("report", "Report complete", final["status_text"],
            {"artifacts": list(artifacts)}, level="success" if status in ("completed", "completed_warnings") else "warning")
    (out / "decision_log.json").write_text(json.dumps(ctx.events, indent=1), encoding="utf-8")
    artifacts["decision_log.json"] = str(out / "decision_log.json")
    return {"final": jsonable(final), "artifacts": artifacts, "status": status}


def _fmt(v) -> str:
    return f"{v:.4f}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def _verify(ctx: RunContext, script: str, data_path, run_score) -> dict:
    try:
        sbx = get_sandbox()
        res = sbx.run(script, files={"dataset_used.csv": data_path}, timeout=600)
    except Exception as exc:  # noqa: BLE001
        ctx.log("report", "Reproducibility check could not run", str(exc)[:400], level="error")
        raise
    m = re.search(r"RESULT (\{.*\})", res.stdout)
    if not res.ok or not m:
        tail = (res.stderr or res.stdout)[-600:]
        ctx.log("report", "Reproducibility check failed", tail, level="error",
                evidence={"backend": res.backend, "timed_out": res.timed_out})
        raise ReportError(f"The generated training script failed in the {res.backend} sandbox"
                          f"{' (timed out)' if res.timed_out else ''}: {tail[-300:]}")
    got = json.loads(m.group(1))["holdout_score"]
    diff = abs(got - run_score) if run_score is not None else None
    ok = diff is not None and diff <= 0.01
    ctx.log("report", "Reproducibility verified" if ok else "Reproducibility mismatch",
            f"Standalone script re-trained the model in the {res.backend} sandbox: holdout score "
            f"{_fmt(got)} vs {_fmt(run_score)} in the run.", {"backend": res.backend, "difference": diff},
            level="success" if ok else "error")
    if not ok:
        raise ReportError(f"The generated script does not reproduce the model: holdout {_fmt(got)} in the "
                          f"sandbox vs {_fmt(run_score)} in the run.")
    return {"status": "verified" if ok else "mismatch", "backend": res.backend, "script_score": got,
            "run_score": run_score, "difference": diff}


def _summary(ctx: RunContext, state: dict, final: dict) -> dict:
    findings = [{"check": f["title"], "severity": f["severity"], "message": f["message"]}
                for f in state.get("findings") or [] if f["severity"] != "none"]
    actions = [e["reason"] for e in ctx.events if e["agent"] == "orchestrator" and e["action"].startswith("Decision: replan")]
    facts = {"target": state["target"], "task": state["task"], "metric": state["metric"],
             "status": final["status_text"], "model": final.get("model_label"),
             "cv_score": final.get("cv_score"), "tas": final.get("tas"), "holdout_score": final.get("holdout_score"),
             "remaining_findings": findings, "corrections_made": actions,
             "iterations": final["iterations"], "rows": state["profile"]["n_rows"]}
    def validate(resp: dict):
        es = resp.get("executive_summary")
        if not isinstance(es, str) or len(es.strip()) < 20:
            return None, "the answer has no 'executive_summary' text"
        lims = resp.get("limitations") or []
        return (es.strip(), [str(x) for x in lims][:4] if isinstance(lims, list) else []), None

    val, _ = ask_llm_validated(ctx, SUMMARY_SYSTEM, facts, agent="report", validate=validate)
    if val is not None:
        ctx.log("report", "LLM wrote executive summary", val[0][:300], llm=True)
        return {"executive_summary": val[0], "limitations": val[1]}
    # template branch: only reachable with use_llm=False
    txt = (f"TrustML trained models to predict '{state['target']}' ({state['task']}) on {state['profile']['n_rows']} rows. "
           f"{final['status_text']} ")
    if final.get("model_label"):
        txt += (f"The selected model is {final['model_label']} with cross-validated {state['metric']} "
                f"{_fmt(final.get('cv_score'))}, trust-adjusted score {_fmt(final.get('tas'))} and holdout "
                f"{state['metric']} {_fmt(final.get('holdout_score'))}. ")
    if actions:
        txt += f"The Methodology Auditor triggered {len(actions)} correction(s): " + " | ".join(actions) + ". "
    if findings:
        txt += f"{len(findings)} audit finding(s) remain (see the audit report)."
    return {"executive_summary": txt.strip(),
            "limitations": ["Performance is estimated on one holdout split of the available data.",
                            "Audit checks use fixed statistical thresholds and can miss subtle leakage."]}
