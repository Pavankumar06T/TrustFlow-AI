"""Systems compared in the benchmark.

trustml              full system (Auditor + replanning + TAS)
trustml_no_auditor   ablation: Auditor removed (select by CV)
trustml_no_replan    ablation: Auditor ranks/rejects, but no replanning loop
linear_pipeline      AutoKaggle-style fixed sequence of the same agents with a code/score reviewer
single_llm           one LLM writes a complete training script, run in the sandbox (needs an API key)
flaml                FLAML AutoML
autogluon            AutoGluon (only if installed)
"""
from __future__ import annotations

import json
import re
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from trustml.config import RunConfig
from trustml.ml.profiling import detect_task
from trustml.ml.splits import METRIC_BY_TASK

SYSTEMS = ["trustml", "trustml_no_auditor", "trustml_no_replan", "linear_pipeline", "single_llm", "flaml", "autogluon"]


def _encode_target(y: pd.Series, task: str) -> pd.Series:
    if task in ("binary", "multiclass"):
        classes = sorted(y.unique().tolist(), key=str)
        return y.map({c: i for i, c in enumerate(classes)}).astype(int)
    return pd.to_numeric(y, errors="coerce").astype(float)


def _simple_split(df: pd.DataFrame, target: str, task: str, seed: int):
    y = _encode_target(df[target], task)
    X = df.drop(columns=[target])
    strat = y if task != "regression" and y.value_counts().min() >= 2 else None
    return train_test_split(X, y, test_size=0.2, random_state=seed, stratify=strat)


# ----------------------------------------------------------------------------- TrustML variants
def _trustml(df, target, seed, bench: dict, **overrides) -> dict:
    from trustml.runner import run_pipeline

    cfg = RunConfig(seed=seed, use_llm=bench.get("llm", False), n_trials=bench.get("n_trials", 8),
                    tune_timeout=bench.get("tune_timeout", 30), max_rows=None, explain=False, verify_code=False,
                    track_mlflow=False, hitl="auto", n_jobs=bench.get("n_jobs", -1),
                    max_iterations=bench.get("max_iterations", 4), **overrides)
    snap = run_pipeline(df, target, cfg, dataset_name=bench.get("dataset", "bench"))
    st = snap["state"]
    final = st.get("final") or {}
    detected = []
    for it in st.get("audit_log") or []:
        for f in it["findings"]:
            if f["severity"] in ("medium", "high", "critical"):
                detected.append({"iteration": it["iteration"], "check": f["check"], "severity": f["severity"],
                                 "columns": f["columns"]})
    return {
        "status": final.get("status") or snap["status"],
        "error": snap.get("error"),
        "metric": st.get("metric"),
        "reported_score": final.get("cv_score"),
        "holdout_score": final.get("holdout_score"),
        "tas": final.get("tas"),
        "model": final.get("best_model"),
        "iterations": len(st.get("history") or []),
        "detected": detected,
        "llm_calls": (snap.get("llm_usage") or {}).get("calls", 0),
        "corrections": [e["reason"] for e in snap["events"] if e["action"].startswith("Decision: replan")],
    }


def run_trustml(df, target, seed, bench):
    return _trustml(df, target, seed, bench)


def run_trustml_no_auditor(df, target, seed, bench):
    return _trustml(df, target, seed, bench, use_auditor=False)


def run_trustml_no_replan(df, target, seed, bench):
    return _trustml(df, target, seed, bench, use_replanning=False)


# ----------------------------------------------------------------------------- linear pipeline
def run_linear_pipeline(df, target, seed, bench):
    """Profiler -> FE -> Selector -> Trainer -> Reviewer, each once, no methodology audit.
    The reviewer (AutoKaggle-style) only checks that training ran and beats the baseline;
    if not, it retries once with the remaining model families."""
    from trustml.agents.feature_engineering import feature_engineering_node
    from trustml.agents.model_selector import model_selector_node
    from trustml.agents.profiler import profiler_node
    from trustml.agents.training import training_node
    from trustml.context import create_context, drop_context
    from trustml.ml.evaluate import holdout_metrics
    from trustml.ml.models import selectable_families
    from trustml.runner import new_run_id

    cfg = RunConfig(seed=seed, use_llm=bench.get("llm", False), n_trials=bench.get("n_trials", 8),
                    tune_timeout=bench.get("tune_timeout", 30), max_rows=None, track_mlflow=False,
                    n_jobs=bench.get("n_jobs", -1))
    rid = "lin-" + new_run_id()
    ctx = create_context(rid, cfg, df=df)
    try:
        state: dict = {"run_id": rid, "target": target, "iteration": 0}
        for node in (profiler_node, feature_engineering_node, model_selector_node, training_node):
            state.update(node(state))
        reviews = 1
        res = [r for r in state["results"] if r["model"] != "dummy" and np.isfinite(r["cv_mean"])]
        dummy = next((r for r in state["results"] if r["model"] == "dummy"), None)
        if not res or (dummy and max(r["cv_mean"] for r in res) <= dummy["cv_mean"]):
            reviews += 1
            tried = [c["family"] for c in state["candidates"]]
            state["plan"] = {**state["plan"], "excluded_families": tried}
            if selectable_families(tried):
                state.update(model_selector_node(state))
                state.update(training_node(state))
                res = [r for r in state["results"] if r["model"] != "dummy"]
        best = max(res, key=lambda r: r["cv_mean"])
        from sklearn.base import clone

        pipe = clone(ctx.pipelines[best["model"]]).fit(ctx.X_train, ctx.y_train)
        hold = holdout_metrics(pipe, ctx.X_test, ctx.y_test, state["task"])
        return {"status": "completed", "metric": state["metric"], "reported_score": best["cv_mean"],
                "holdout_score": hold.get(state["metric"]), "model": best["model"], "iterations": reviews,
                "detected": [], "llm_calls": ctx.llm.usage.calls if ctx.llm else 0}
    finally:
        drop_context(rid)


# ----------------------------------------------------------------------------- single LLM agent
SINGLE_LLM_SYSTEM = (
    "You are a data scientist. Write ONE complete Python script (pandas, numpy, scikit-learn, xgboost and "
    "lightgbm are installed; no internet) that trains the best model you can. Requirements: read 'data.csv'; "
    "the target column is given; encode the target exactly as instructed; hold out 20% with "
    "train_test_split(random_state=SEED, stratify=y for classification); report 5-fold CV {metric} on the "
    "training part and {metric} on the holdout. Also list any data problems you notice (leakage, duplicates). "
    "The LAST line printed must be: RESULT {{\"cv_score\": float, \"holdout_score\": float, "
    "\"warnings\": [{{\"column\": str or null, \"issue\": str}}]}}. "
    "Output JSON: {{\"code\": \"<the full python script>\"}}"
)


def run_single_llm(df, target, seed, bench):
    from trustml.llm import LLMClient
    from trustml.sandbox import get_sandbox

    llm = LLMClient(enabled=True)
    if not llm.available:
        return {"status": "error", "error": "single_llm needs an LLM API key (none configured)"}
    task = detect_task(df[target])
    metric = METRIC_BY_TASK[task]
    encode = ("map the target classes sorted by str(value) to integers 0..k-1" if task != "regression"
              else "use the target as float")
    sample = df.head(8).to_csv(index=False)
    dtypes = {c: str(t) for c, t in df.dtypes.items()}
    tmp = Path(tempfile.mkdtemp(prefix="single_llm_"))
    data = tmp / "data.csv"
    df.to_csv(data, index=False)
    sbx = get_sandbox()
    feedback = ""
    calls_before = llm.usage.calls
    for attempt in range(3):
        user = (f"SEED = {seed}\nTarget column: {target!r} ({task}); {encode}. Metric: {metric} "
                f"(sklearn scorer name '{metric}').\nRows: {len(df)}. dtypes: {json.dumps(dtypes)}\n"
                f"First rows:\n{sample}\n{feedback}")
        out = llm.complete_json(SINGLE_LLM_SYSTEM.format(metric=metric), user, max_tokens=4000, temperature=0.2)
        code = (out or {}).get("code")
        if not code:
            feedback = "Previous answer had no 'code' field."
            continue
        res = sbx.run(code, files={"data.csv": data}, timeout=900)
        m = re.findall(r"RESULT (\{.*\})", res.stdout)
        if res.ok and m:
            try:
                r = json.loads(m[-1])
                warns = r.get("warnings") or []
                detected = [{"check": "llm_warning", "severity": "medium",
                             "columns": [w.get("column")] if isinstance(w, dict) and w.get("column") else [],
                             "issue": (w.get("issue") if isinstance(w, dict) else str(w))} for w in warns]
                return {"status": "completed", "metric": metric, "reported_score": float(r["cv_score"]),
                        "holdout_score": float(r["holdout_score"]), "iterations": attempt + 1,
                        "detected": detected, "llm_calls": llm.usage.calls - calls_before,
                        "sandbox": res.backend}
            except (ValueError, KeyError, TypeError) as exc:
                feedback = f"The RESULT line could not be parsed: {exc}"
                continue
        feedback = f"The previous script failed. stderr tail:\n{(res.stderr or res.stdout)[-1500:]}\nFix it."
    return {"status": "failed", "metric": metric, "error": feedback[:500], "llm_calls": llm.usage.calls - calls_before}


# ----------------------------------------------------------------------------- FLAML / AutoGluon
FLAML_METRIC = {"roc_auc": "roc_auc", "f1_macro": "macro_f1", "r2": "r2"}


def _score(model, X, y, metric: str) -> float:
    """Holdout score that works for any estimator with predict / predict_proba."""
    from sklearn import metrics as skm

    if metric == "roc_auc":
        return float(skm.roc_auc_score(y, np.asarray(model.predict_proba(X))[:, 1]))
    if metric == "f1_macro":
        return float(skm.f1_score(y, model.predict(X), average="macro"))
    return float(skm.r2_score(y, model.predict(X)))


def _to_category(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X.columns = [re.sub(r"[^0-9A-Za-z_]", "_", str(c)) for c in X.columns]  # LightGBM rejects JSON chars
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype(str).astype("category")
    return X


def run_flaml(df, target, seed, bench):
    from flaml import AutoML

    task = detect_task(df[target])
    metric = METRIC_BY_TASK[task]
    Xtr, Xte, ytr, yte = _simple_split(df, target, task, seed)
    Xtr, Xte = _to_category(Xtr), _to_category(Xte)
    automl = AutoML()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        automl.fit(Xtr, ytr, task="classification" if task != "regression" else "regression",
                   metric=FLAML_METRIC[metric], time_budget=bench.get("automl_budget", 60), seed=seed,
                   verbose=0, eval_method="cv", n_splits=5, n_jobs=max(1, bench.get("n_jobs", 1)))
    hold = _score(automl, Xte, yte, metric)
    return {"status": "completed", "metric": metric, "reported_score": 1 - automl.best_loss,
            "holdout_score": float(hold), "model": automl.best_estimator, "iterations": 1, "detected": []}


def run_autogluon(df, target, seed, bench):
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError:
        return {"status": "skipped", "error": "autogluon not installed"}
    task = detect_task(df[target])
    metric = METRIC_BY_TASK[task]
    Xtr, Xte, ytr, yte = _simple_split(df, target, task, seed)
    train = Xtr.assign(**{target: ytr})
    pred = TabularPredictor(label=target, eval_metric=metric, path=tempfile.mkdtemp(prefix="ag_"), verbosity=0)
    pred.fit(train, time_limit=bench.get("automl_budget", 60), presets="medium_quality")
    lb = pred.leaderboard(silent=True)
    hold = pred.evaluate(Xte.assign(**{target: yte}), silent=True)[metric]
    return {"status": "completed", "metric": metric, "reported_score": float(lb["score_val"].max()),
            "holdout_score": float(hold), "model": str(lb.iloc[0]["model"]), "iterations": 1, "detected": []}


RUNNERS = {
    "trustml": run_trustml,
    "trustml_no_auditor": run_trustml_no_auditor,
    "trustml_no_replan": run_trustml_no_replan,
    "linear_pipeline": run_linear_pipeline,
    "single_llm": run_single_llm,
    "flaml": run_flaml,
    "autogluon": run_autogluon,
}


def run_system(name: str, df: pd.DataFrame, target: str, seed: int, bench: dict) -> dict:
    t = time.time()
    try:
        out = RUNNERS[name](df, target, seed, bench)
    except Exception as exc:  # noqa: BLE001
        out = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    out["runtime"] = round(time.time() - t, 2)
    return out
