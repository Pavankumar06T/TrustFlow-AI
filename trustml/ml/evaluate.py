"""Holdout metrics, SHAP and permutation importance."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.inspection import permutation_importance

from trustml.errors import ReportError
from trustml.ml.models import TREE_FAMILIES
from trustml.ml.preprocessing import original_column


def holdout_metrics(pipe, X_test, y_test, task: str) -> dict:
    out: dict = {}
    pred = pipe.predict(X_test)
    if task in ("binary", "multiclass"):
        out["accuracy"] = float(skm.accuracy_score(y_test, pred))
        out["balanced_accuracy"] = float(skm.balanced_accuracy_score(y_test, pred))
        avg = "binary" if task == "binary" else "macro"
        out["f1"] = float(skm.f1_score(y_test, pred, average=avg, zero_division=0))
        out["f1_macro"] = float(skm.f1_score(y_test, pred, average="macro", zero_division=0))
        if hasattr(pipe, "predict_proba"):
            try:
                proba = pipe.predict_proba(X_test)
                if task == "binary":
                    out["roc_auc"] = float(skm.roc_auc_score(y_test, proba[:, 1]))
                else:
                    out["roc_auc"] = float(skm.roc_auc_score(y_test, proba, multi_class="ovr",
                                                             labels=list(range(proba.shape[1]))))
            except ValueError as exc:
                raise ReportError(f"Holdout ROC AUC could not be computed: {exc}") from exc
        labels = sorted(np.unique(np.concatenate([np.asarray(y_test), np.asarray(pred)])).tolist())
        out["confusion_matrix"] = {"labels": labels,
                                   "matrix": skm.confusion_matrix(y_test, pred, labels=labels).tolist()}
    else:
        out["r2"] = float(skm.r2_score(y_test, pred))
        out["rmse"] = float(np.sqrt(skm.mean_squared_error(y_test, pred)))
        out["mae"] = float(skm.mean_absolute_error(y_test, pred))
        n = min(len(pred), 1500)
        sel = np.random.default_rng(0).choice(len(pred), n, replace=False) if len(pred) > n else np.arange(len(pred))
        out["pred_vs_actual"] = {"y": np.asarray(y_test)[sel].round(5).tolist(),
                                 "pred": np.asarray(pred)[sel].round(5).tolist()}
    return out


def shap_importance(pipe, X_sample: pd.DataFrame, family: str, spec: dict, top: int = 20) -> dict | None:
    """Mean |SHAP| per transformed feature, plus aggregation per original column."""
    try:
        import shap
    except ImportError as exc:
        raise ReportError("SHAP is not installed (pip install shap).") from exc
    pre = pipe[:-1]
    model = pipe.named_steps["model"]
    Xt = pre.transform(X_sample)
    Xt = np.asarray(Xt, dtype=float)
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if family in TREE_FAMILIES:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(Xt, check_additivity=False)
        elif family == "linear":
            explainer = shap.LinearExplainer(model, Xt)
            sv = explainer.shap_values(Xt)
        else:
            return None
    arr = np.abs(np.asarray(sv, dtype=float)) if not isinstance(sv, list) else np.abs(np.stack(sv, axis=-1))
    f_axis = [i for i, d in enumerate(arr.shape) if d == len(names)]
    if not f_axis:
        return None
    ax = 1 if arr.ndim >= 2 and arr.shape[1] == len(names) else f_axis[0]
    other = tuple(i for i in range(arr.ndim) if i != ax)
    imp = arr.mean(axis=other)
    feat = {n.split("__", 1)[-1]: float(v) for n, v in zip(names, imp)}
    by_col: dict[str, float] = {}
    for n, v in zip(names, imp):
        c = original_column(n, spec)
        by_col[c] = by_col.get(c, 0.0) + float(v)
    feat_sorted = dict(sorted(feat.items(), key=lambda kv: -kv[1])[:top])
    col_sorted = dict(sorted(by_col.items(), key=lambda kv: -kv[1])[:top])
    return {"features": feat_sorted, "columns": col_sorted, "n_samples": int(len(X_sample))}


def permutation_scores(pipe, X_test, y_test, metric: str, seed: int, top: int = 20) -> dict:
    n = min(len(X_test), 2000)
    Xs = X_test.sample(n=n, random_state=seed) if len(X_test) > n else X_test
    ys = y_test.loc[Xs.index]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = permutation_importance(pipe, Xs, ys, scoring=metric, n_repeats=5, random_state=seed, n_jobs=1)
    pairs = sorted(zip(Xs.columns, res.importances_mean, res.importances_std), key=lambda t: -t[1])[:top]
    return {c: {"mean": float(m), "std": float(s)} for c, m, s in pairs}
