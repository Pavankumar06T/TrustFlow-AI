"""Model Selector: the LLM proposes candidate model families (from an allowed list) plus a dummy baseline."""
from __future__ import annotations

from trustml.agents.common import agent_node, ask_llm_validated
from trustml.context import RunContext
from trustml.ml.models import FAMILIES, display_label, selectable_families

SYSTEM = (
    "You are the Model Selector agent of an AutoML system. Choose candidate model families for a "
    "tabular problem from the allowed list only, considering dataset size, feature types, class "
    "imbalance and previous results. Output JSON: {\"candidates\": [{\"family\": str, \"reason\": str}]}"
)


def _rule_choice(n_rows: int, n_feats: int, pool: list[str], k: int) -> list[str]:
    if n_rows < 1500:
        prefs = ["linear", "random_forest", "extra_trees", "xgboost", "lightgbm", "hist_gb"]
    else:
        prefs = ["lightgbm", "xgboost", "linear", "random_forest", "hist_gb", "extra_trees"]
    return [f for f in prefs if f in pool][:k]


@agent_node("model_selector")
def model_selector_node(state: dict, ctx: RunContext) -> dict:
    cfg, plan, spec = ctx.config, state["plan"], state["feature_spec"]
    pool = selectable_families(plan.get("excluded_families"))
    n_rows = len(ctx.X_train)
    n_feats = sum(len(spec[k]) for k in ("numeric", "categorical", "high_card", "datetime"))
    k = cfg.max_candidates

    def validate(resp: dict):
        items = resp.get("candidates")
        if not isinstance(items, list):
            return None, "the answer has no 'candidates' list"
        picks, reasons, bad = [], {}, []
        for c in items:
            fam = c.get("family") if isinstance(c, dict) else None
            if fam in pool and fam not in picks:
                picks.append(fam)
                reasons[fam] = str(c.get("reason", ""))[:300]
            elif fam not in pool:
                bad.append(fam if fam else str(c)[:40])
        if not picks:
            return None, f"no allowed model family was chosen (allowed: {pool})"
        return (picks[:k], reasons, bad), None

    prev = [{"model": r["model"], "cv": round(r["cv_mean"], 4), "gap": r.get("gap")}
            for r in state.get("results") or []]
    val, _ = ask_llm_validated(ctx, SYSTEM, {
        "task": state["task"], "metric": state["metric"], "n_train_rows": n_rows, "n_features": n_feats,
        "n_numeric": len(spec["numeric"]), "n_categorical": len(spec["categorical"]) + len(spec["high_card"]),
        "minority_ratio": state["profile"].get("minority_ratio"),
        "allowed_families": {f: display_label(f, state["task"]) for f in pool}, "max_candidates": k,
        "previous_results": prev, "excluded": plan.get("excluded_families", []),
    }, agent="model_selector", validate=validate)
    if val is not None:
        chosen, reasons, bad = val
        used_llm = True
        if bad:
            ctx.log("model_selector", "Guardrail: ignored model families that are not allowed",
                    f"{bad} are not in {pool}.", level="warning", llm=True)
    else:
        # rule-based branch: only reachable with use_llm=False
        chosen = _rule_choice(n_rows, n_feats, pool, k)
        reasons = {f: "rule: default choice for this data size" for f in chosen}
        used_llm = False

    candidates = [{"family": "dummy", "label": FAMILIES["dummy"].label,
                   "reason": "baseline: predicts the class prior / mean"}]
    candidates += [{"family": f, "label": display_label(f, state["task"]), "reason": reasons.get(f, "")} for f in chosen]
    ctx.log("model_selector", "Selected candidate models",
            f"{', '.join(display_label(f, state['task']) for f in chosen)} + dummy baseline "
            f"({n_rows} training rows, {n_feats} features).",
            {"candidates": {c["family"]: c["reason"] for c in candidates}}, llm=used_llm)
    return {"candidates": candidates}
