"""Data Profiler: detects the task, profiles the data and materialises the plan
(row cap, de-duplication, holdout split). It observes; it does not correct
methodology on its own - corrections arrive through audit -> replan."""
from __future__ import annotations

import pandas as pd

from trustml.agents.common import agent_node, ask_llm_validated, compact_profile
from trustml.context import RunContext
from trustml.ml.profiling import profile_dataframe, row_hashes
from trustml.ml.splits import METRIC_BY_TASK, holdout_split
from trustml.state import default_plan

NA_VALUES = ["?", "NA", "N/A", "na", "n/a", "null", "NULL", "None", ""]

SYSTEM = (
    "You are the Data Profiler agent of an AutoML system. You receive a statistical profile of a "
    "tabular dataset. Point out columns whose NAME or meaning suggests they would not be available at "
    "prediction time or are derived from the target (e.g. outcome dates, post-event status, IDs). "
    "Do not invent numbers. Output JSON: {\"suspicious_columns\": [{\"column\": str, \"reason\": str}], "
    "\"notes\": str}"
)


def load_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, na_values=NA_VALUES, keep_default_na=True, low_memory=False)


def cap_rows(df: pd.DataFrame, prof: dict, max_rows: int, seed: int) -> pd.DataFrame:
    """Sample at most `max_rows` rows, keeping whole groups and original order."""
    groups = prof.get("group_candidates") or []
    if groups:
        col = max(groups, key=lambda g: g["rows_per_group"])["column"]
        keys = df[col].astype(str)
        uniq = keys.drop_duplicates().sample(frac=1.0, random_state=seed)
        sizes = keys.value_counts()
        chosen, total = [], 0
        for k in uniq:
            if total >= max_rows:
                break
            chosen.append(k)
            total += int(sizes[k])
        return df[keys.isin(set(chosen))]
    return df.sample(n=max_rows, random_state=seed).sort_index()


def dedupe_mask(X: pd.DataFrame) -> pd.Series:
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    h = row_hashes(X, near=True, scale=X[num].std() if num else None)
    return ~h.duplicated(keep="first")


@agent_node("profiler")
def profiler_node(state: dict, ctx: RunContext) -> dict:
    cfg = ctx.config
    target = state["target"]
    if ctx.df_raw is None:
        ctx.df_raw = load_csv(ctx.source_path)
    first = not state.get("profile")

    if first:
        df = ctx.df_raw
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in the dataset.")
        n0 = len(df)
        df = df[df[target].notna()].reset_index(drop=True)
        if len(df) < n0:
            ctx.log("profiler", "Removed rows with missing target", f"{n0 - len(df)} rows had no label.",
                    {"rows_removed": n0 - len(df)})
        prof = profile_dataframe(df, target)
        if cfg.max_rows and len(df) > cfg.max_rows:
            df = cap_rows(df, prof, cfg.max_rows, cfg.seed).reset_index(drop=True)
            ctx.log("profiler", "Capped dataset size",
                    f"Sampled {len(df)} of {prof['n_rows']} rows (max_rows={cfg.max_rows}) keeping whole "
                    f"groups and the original row order.", {"rows_before": prof["n_rows"], "rows_after": len(df)})
            prof = profile_dataframe(df, target)
        ctx.df_raw = df
        task = prof["task"]
        metric = METRIC_BY_TASK[task]
        plan = default_plan(task)
        roles: dict[str, int] = {}
        for c in prof["columns"]:
            roles[c["role"]] = roles.get(c["role"], 0) + 1
        ctx.log("profiler", f"Detected task: {task}",
                f"Target '{target}' -> {task}; optimisation metric {metric}.",
                {"n_rows": prof["n_rows"], "n_features": prof["n_cols"], "roles": roles,
                 "class_balance": prof.get("class_balance"), "duplicate_frac": prof["duplicate_frac"]})
        for w in prof["warnings"]:
            ctx.log("profiler", "Observation", w, level="warning")

        known = {c["name"] for c in prof["columns"]}

        def validate(resp: dict):
            items = resp.get("suspicious_columns")
            if not isinstance(items, list):
                return None, "the answer has no 'suspicious_columns' list"
            good = [s for s in items if isinstance(s, dict) and s.get("column") in known]
            unknown = [s.get("column") if isinstance(s, dict) else str(s)[:40] for s in items if s not in good]
            return (good, unknown), None

        val, resp = ask_llm_validated(ctx, SYSTEM, {"target": target, "profile": compact_profile(prof)},
                                      agent="profiler", validate=validate)
        if val is not None:
            sus, unknown = val
            if unknown:
                ctx.log("profiler", "Guardrail: ignored columns that do not exist",
                        f"The LLM named {unknown}; they are not in the dataset.", level="warning", llm=True)
            prof["llm_notes"] = {"suspicious_columns": sus, "notes": str(resp.get("notes", ""))[:800]}
            ctx.log("profiler", "LLM review of column semantics",
                    prof["llm_notes"]["notes"] or "No column looks suspicious by name.",
                    {"suspicious_columns": sus}, llm=True)
    else:
        prof, plan, task, metric = state["profile"], dict(state["plan"]), state["task"], state["metric"]

    # ---- materialise the plan
    work = ctx.df_raw
    X_all = work.drop(columns=[target])
    if plan.get("dedupe"):
        feats = [c for c in X_all.columns if c not in plan.get("drop_columns", [])]
        keep = dedupe_mask(X_all[feats])
        removed = int((~keep).sum())
        work = work[keep.to_numpy()]
        ctx.log("profiler", "Removed duplicate rows",
                f"De-duplicated on all feature columns (exact + near-duplicates): {removed} rows removed.",
                {"rows_removed": removed, "rows_left": len(work)})
    work = work.reset_index(drop=True)
    y_raw = work[target]
    if task in ("binary", "multiclass"):
        classes = sorted(y_raw.unique().tolist(), key=lambda v: str(v))
        mapping = {c: i for i, c in enumerate(classes)}
        y = y_raw.map(mapping).astype(int)
        ctx.label_classes = classes
    else:
        y = pd.to_numeric(y_raw, errors="coerce").astype(float)
        ctx.label_classes = None
    X = work.drop(columns=[target])

    tr, te = holdout_split(X, y, plan, cfg.test_size, cfg.seed, task)
    ctx.X_train = X.iloc[tr].reset_index(drop=True)
    ctx.y_train = y.iloc[tr].reset_index(drop=True)
    ctx.X_test = X.iloc[te].reset_index(drop=True)
    ctx.y_test = y.iloc[te].reset_index(drop=True)
    gc = plan.get("group_col")
    ctx.groups_train = ctx.X_train[gc].astype(str) if plan.get("split") == "group" and gc else None
    detail = {"stratified": "stratified random split", "kfold": "random split",
              "group": f"group split on '{gc}' (no entity in both sets)",
              "time": f"time split on '{plan.get('time_col')}' (test = most recent rows)"}[plan["split"]]
    ctx.log("profiler", "Created holdout split", f"{detail}: {len(tr)} train / {len(te)} test rows.",
            {"split": plan["split"], "train_rows": len(tr), "test_rows": len(te)})
    return {"profile": prof, "plan": plan, "task": task, "metric": metric}
