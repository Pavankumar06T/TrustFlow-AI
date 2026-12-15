"""Feature Engineering: builds a leak-safe feature specification.

All learned transformations live in the sklearn Pipeline (fit inside CV folds).
Engineered features come from a fixed safe menu (no arbitrary code).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from trustml.agents.common import agent_node, ask_llm_validated
from trustml.context import RunContext
from trustml.ml.preprocessing import FEATURE_MENU, recipe_name

SYSTEM = (
    "You are the Feature Engineering agent of an AutoML system. Propose at most 4 new features for "
    "the model, chosen ONLY from this menu of safe recipes: " + "; ".join(FEATURE_MENU.values()) +
    ". Use only the numeric columns provided. Prefer features with a clear rationale (skewed money/count "
    "columns -> log1p; meaningful ratios). Output JSON: {\"features\": [recipe objects], \"reason\": str}"
)


def _rule_features(ctx: RunContext, numeric: list[str], task: str) -> list[dict]:
    X = ctx.X_train
    out: list[dict] = []
    for c in numeric:
        v = pd.to_numeric(X[c], errors="coerce")
        if v.min() >= 0 and v.skew() > 2 and v.nunique() > 10:
            out.append({"op": "log1p", "col": c})
        if len(out) >= 2:
            break
    if len(numeric) >= 2:
        Xs = X[numeric].apply(pd.to_numeric, errors="coerce")
        Xs = Xs.fillna(Xs.median())
        n = min(len(Xs), 3000)
        idx = Xs.sample(n=n, random_state=0).index if len(Xs) > n else Xs.index
        fn = mutual_info_classif if task != "regression" else mutual_info_regression
        mi = fn(Xs.loc[idx].to_numpy(), ctx.y_train.loc[idx].to_numpy(), random_state=0)
        top = [numeric[i] for i in np.argsort(-mi)[:3]]
        if len(top) >= 2:
            out.append({"op": "ratio", "a": top[0], "b": top[1]})
            out.append({"op": "product", "a": top[0], "b": top[1]})
        if len(top) >= 3:
            out.append({"op": "diff", "a": top[0], "b": top[2]})
    return out[:4]


def _valid_recipe(r: dict, numeric: set[str]) -> bool:
    if not isinstance(r, dict) or r.get("op") not in FEATURE_MENU:
        return False
    if r["op"] == "log1p":
        return r.get("col") in numeric
    return r.get("a") in numeric and r.get("b") in numeric and r.get("a") != r.get("b")


@agent_node("feature_engineering")
def feature_engineering_node(state: dict, ctx: RunContext) -> dict:
    prof, plan = state["profile"], dict(state["plan"])
    dropped: dict[str, str] = {}
    for c in prof.get("id_like", []):
        dropped[c] = "identifier (unique per row)"
    for c in prof.get("constant", []):
        dropped[c] = "constant column"
    for c in prof.get("text", []):
        dropped[c] = "free text (not modelled)"
    for g in prof.get("group_candidates", []):
        dropped[g["column"]] = "entity key (used only for grouping)"
    for r in prof["columns"]:
        if r["missing"] > 0.95:
            dropped[r["name"]] = "more than 95% missing"
    for c in plan.get("drop_columns", []):
        dropped[c] = "removed after audit (leakage)"

    roles = {r["name"]: r["role"] for r in prof["columns"]}
    spec = {
        "numeric": [c for c, r in roles.items() if r == "numeric" and c not in dropped],
        "categorical": [c for c, r in roles.items() if r == "categorical" and c not in dropped],
        "high_card": [c for c, r in roles.items() if r == "high_card" and c not in dropped],
        "datetime": [c for c, r in roles.items() if r == "datetime" and c not in dropped],
        "engineered": [],
        "dropped": dropped,
    }
    num_set = set(spec["numeric"])

    engineered = [r for r in plan.get("engineered", []) if _valid_recipe(r, num_set)]
    if plan.get("add_features") and not engineered and num_set:
        def validate(resp: dict):
            items = resp.get("features")
            if not isinstance(items, list):
                return None, "the answer has no 'features' list"
            good = [r for r in items if _valid_recipe(r, num_set)][:4]
            bad = [r for r in items if not _valid_recipe(r, num_set)]
            if items and not good:
                return None, (f"none of the proposed recipes is valid (ops: {list(FEATURE_MENU)}, numeric "
                              f"columns only): {bad[:3]}")
            return (good, bad), None

        val, resp = ask_llm_validated(ctx, SYSTEM, {
            "task": state["task"], "target": state["target"],
            "numeric_columns": [{"name": r["name"], **{k: round(v, 3) for k, v in r.get("stats", {}).items()},
                                 "skew": round(r.get("skew", 0.0), 2)}
                                for r in prof["columns"] if r["name"] in num_set][:40],
        }, agent="feature_engineering", validate=validate)
        if val is not None:
            engineered, bad = val
            if bad:
                ctx.log("feature_engineering", "Guardrail: rejected feature recipes",
                        f"Not on the safe menu or not numeric columns: {bad[:4]}", level="warning", llm=True)
            ctx.log("feature_engineering",
                    "LLM chose engineered features" if engineered else "LLM chose not to add features",
                    str(resp.get("reason", ""))[:400], {"features": [recipe_name(r) for r in engineered]}, llm=True)
        else:
            # rule-based branch: only reachable with use_llm=False
            engineered = _rule_features(ctx, spec["numeric"], state["task"])
            ctx.log("feature_engineering", "Added engineered features (rules)",
                    "log1p of skewed non-negative columns and interactions of the most informative columns.",
                    {"features": [recipe_name(r) for r in engineered]})
        plan["engineered"] = engineered
    spec["engineered"] = engineered

    audit_drops = {c: r for c, r in dropped.items() if r.startswith("removed after audit")}
    ctx.log("feature_engineering", "Built leak-safe preprocessing pipeline",
            "Median imputation + scaling for numeric, one-hot for low-cardinality, cross-fitted target "
            "encoding for high-cardinality categoricals, calendar parts for dates. Every transformer is "
            "fit inside the CV training folds.",
            {"numeric": len(spec["numeric"]), "categorical": len(spec["categorical"]),
             "high_cardinality": len(spec["high_card"]), "datetime": len(spec["datetime"]),
             "engineered": [recipe_name(r) for r in engineered],
             "dropped": dropped})
    if audit_drops:
        ctx.log("feature_engineering", "Removed leaky columns", f"Columns dropped on the Auditor's diagnosis: "
                f"{list(audit_drops)}", {"columns": list(audit_drops)}, level="warning")
    return {"feature_spec": spec, "plan": plan}
