"""Deterministic methodology checks.

Every check returns a list of findings. A finding always carries numeric
evidence; severity "none" means the check passed. The LLM may later explain
findings, but it never creates them.

Finding schema:
    id, check, title, severity, weight, scope ("dataset" | "model"), model,
    columns, evidence, message, route, action
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from trustml.config import SEVERITY_WEIGHTS, AuditThresholds, RunConfig
from trustml.errors import AuditCheckError
from trustml.ml.models import FAMILIES
from trustml.ml.preprocessing import make_pipeline, original_column, single_column_spec, used_columns
from trustml.ml.profiling import row_hashes
from trustml.ml.splits import time_order
from trustml.ml.tuning import cv_score

SEVERITY_ORDER = ["none", "low", "medium", "high", "critical"]

CHECK_TITLES = {
    "target_leakage": "Target leakage",
    "distribution_shift": "Train/test distribution (adversarial validation)",
    "duplicate_leakage": "Duplicate leakage",
    "preprocessing_leakage": "Preprocessing leakage",
    "temporal_leakage": "Temporal leakage",
    "cv_scheme": "Validation scheme",
    "fitting": "Over / under-fitting",
}


@dataclass
class AuditData:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    groups_train: pd.Series | None
    task: str
    metric: str
    spec: dict
    plan: dict
    profile: dict
    results: list[dict]
    pipelines: dict[str, Any]
    cv: Any
    config: RunConfig

    @property
    def th(self) -> AuditThresholds:
        return self.config.thresholds

    @property
    def seed(self) -> int:
        return self.config.seed

    def best_result(self) -> dict | None:
        rs = [r for r in self.results if r["model"] != "dummy" and np.isfinite(r.get("cv_mean", np.nan))]
        return max(rs, key=lambda r: r["cv_mean"]) if rs else None

    def dummy_result(self) -> dict | None:
        return next((r for r in self.results if r["model"] == "dummy"), None)


def finding(check: str, severity: str, message: str, evidence: dict, *, columns=None,
            route: str | None = None, action: dict | None = None, scope: str = "dataset",
            model: str | None = None, title: str | None = None, status: str | None = None) -> dict:
    """status: pass | flag | not_applicable | error (a crashed check is never shown as a pass)."""
    return {
        "check": check,
        "title": title or CHECK_TITLES.get(check, check),
        "status": status or ("pass" if severity == "none" else "flag"),
        "severity": severity,
        "weight": SEVERITY_WEIGHTS[severity],
        "scope": scope,
        "model": model,
        "columns": list(columns or []),
        "evidence": evidence,
        "message": message,
        "route": route if severity in ("medium", "high", "critical") else None,
        "action": action if severity in ("medium", "high", "critical") else None,
    }


def _downgrade(sev: str, steps: int = 1) -> str:
    return SEVERITY_ORDER[max(0, SEVERITY_ORDER.index(sev) - steps)]


def _clf(task: str) -> bool:
    return task in ("binary", "multiclass")


def _quiet(fn: Callable, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def _score_on_split(pipe, Xtr, ytr, Xte, yte, metric: str) -> float:
    from sklearn.base import clone
    from sklearn.metrics import get_scorer

    p = clone(pipe)
    _quiet(p.fit, Xtr, ytr)
    try:
        return float(get_scorer(metric)(p, Xte, yte))
    except ValueError as exc:
        raise AuditCheckError(f"{metric} could not be computed on a validation split: {exc}") from exc


def not_applicable(check: str, why: str) -> list[dict]:
    return [finding(check, "none", f"Not applicable: {why}", {}, status="not_applicable")]


# ----------------------------------------------------------------------------- 1. target leakage
def check_target_leakage(d: AuditData) -> list[dict]:
    cols = used_columns(d.spec)
    if not cols:
        return not_applicable("target_leakage", "the model uses no input columns.")
    th = d.th
    X, y = d.X_train, d.y_train
    n = min(len(X), 5000)
    Xs = X.sample(n=n, random_state=d.seed) if len(X) > n else X
    ys = y.loc[Xs.index]
    enc = pd.DataFrame(index=Xs.index)
    discrete = []
    for c in cols:
        s = Xs[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and c not in d.spec.get("datetime", []):
            enc[c] = s.astype(float).fillna(s.astype(float).median())
            discrete.append(False)
        else:
            enc[c] = pd.factorize(s.astype(str))[0]
            discrete.append(True)
    mi_fn = mutual_info_classif if _clf(d.task) else mutual_info_regression
    mi = _quiet(mi_fn, enc.to_numpy(dtype=float), ys.to_numpy(), discrete_features=np.array(discrete),
                random_state=d.seed)
    mi_s = pd.Series(mi, index=cols).sort_values(ascending=False)
    top = list(mi_s.index[: th.leak_max_features])

    best = d.best_result()
    full = best["cv_mean"] if best else float("nan")
    scores = {}
    for c in top:
        est = (DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=d.seed) if _clf(d.task)
               else DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=d.seed))
        pipe = make_pipeline(single_column_spec(d.spec, c), est, d.seed)
        scores[c] = cv_score(pipe, X, y, d.cv, d.metric, groups=d.groups_train)["cv_mean"]

    crit, high = (th.leak_clf_critical, th.leak_clf_high) if _clf(d.task) else (th.leak_reg_critical, th.leak_reg_high)
    out = []
    for c, s in scores.items():
        if not np.isfinite(s):
            continue
        sev = "none"
        if s >= crit:
            sev = "critical"
        elif s >= high and np.isfinite(full) and s >= th.leak_relative_to_full * full:
            sev = "high"
        if sev != "none":
            out.append(finding(
                "target_leakage", sev,
                f"Column '{c}' alone predicts the target with {d.metric}={s:.3f} "
                f"(full model {full:.3f}). A feature this predictive is usually derived from the label "
                f"or unavailable at prediction time.",
                {"column": c, "single_feature_score": round(s, 4), "full_model_score": round(full, 4),
                 "mutual_information": round(float(mi_s[c]), 4), "metric": d.metric,
                 "threshold_critical": crit, "threshold_high": high},
                columns=[c], route="feature_engineering",
                action={"type": "drop_columns", "columns": [c]},
            ))
    if not out:
        top3 = {c: round(scores[c], 4) for c in list(scores)[:3] if np.isfinite(scores[c])}
        out.append(finding("target_leakage", "none",
                           f"No single feature predicts the target suspiciously well (top: {top3}).",
                           {"single_feature_scores": {k: round(v, 4) for k, v in scores.items() if np.isfinite(v)},
                            "mutual_information_top": {k: round(float(v), 4) for k, v in mi_s.head(5).items()},
                            "full_model_score": round(full, 4) if np.isfinite(full) else None}))
    return out


# ----------------------------------------------------------------------------- 2. adversarial validation
def check_distribution_shift(d: AuditData) -> list[dict]:
    if d.X_test is None or len(d.X_test) < 20:
        return not_applicable("distribution_shift", "the holdout set has fewer than 20 rows.")
    cols = used_columns(d.spec)
    spec = {k: v for k, v in d.spec.items() if k != "engineered"}
    a = d.X_train[cols].sample(n=min(len(d.X_train), 4000), random_state=d.seed)
    b = d.X_test[cols].sample(n=min(len(d.X_test), 4000), random_state=d.seed)
    A = pd.concat([a, b], ignore_index=True)
    lab = pd.Series(np.r_[np.zeros(len(a), int), np.ones(len(b), int)])
    est = FAMILIES["lightgbm"].make("binary", {"n_estimators": 100, "num_leaves": 15}, d.seed, 1) \
        if FAMILIES["lightgbm"].available else FAMILIES["hist_gb"].make("binary", {}, d.seed, 1)
    pipe = make_pipeline(spec, est, d.seed)
    auc = cv_score(pipe, A, lab, StratifiedKFold(5, shuffle=True, random_state=d.seed), "roc_auc")["cv_mean"]
    th = d.th
    sev = "high" if auc >= th.adv_high else "medium" if auc >= th.adv_medium else "none"
    top_cols: dict[str, float] = {}
    if sev != "none":
        p = _quiet(pipe.fit, A, lab)
        imp = getattr(p.named_steps["model"], "feature_importances_", None)
        if imp is not None:
            names = p.named_steps["prep"].get_feature_names_out()
            for nme, v in zip(names, imp):
                c = original_column(nme, d.spec)
                top_cols[c] = top_cols.get(c, 0.0) + float(v)
            tot = sum(top_cols.values()) or 1.0
            top_cols = dict(sorted(((k, round(v / tot, 3)) for k, v in top_cols.items()), key=lambda kv: -kv[1])[:5])
    expected = d.plan.get("split") in ("time", "group")
    if expected and sev != "none":
        sev = _downgrade(sev)
    msg = (f"A classifier separates training rows from holdout rows with AUC={auc:.3f} "
           f"(0.5 = indistinguishable).")
    if sev != "none":
        msg += f" Most separating columns: {list(top_cols)}."
        if expected:
            msg += f" Some shift is expected under a {d.plan.get('split')} split."
    return [finding("distribution_shift", sev, msg,
                    {"adversarial_auc": round(auc, 4), "top_drift_columns": top_cols,
                     "split": d.plan.get("split")},
                    columns=list(top_cols)[:3], route="profiler", action={"type": "review_split"})]


# ----------------------------------------------------------------------------- 3. duplicates
def check_duplicates(d: AuditData) -> list[dict]:
    cols = used_columns(d.spec)
    if not cols:
        return not_applicable("duplicate_leakage", "the model uses no input columns.")
    num = [c for c in cols if pd.api.types.is_numeric_dtype(d.X_train[c])]
    scale = d.X_train[num].std() if num else None
    stats = {}
    for mode in ("exact", "near"):
        htr = row_hashes(d.X_train[cols], near=mode == "near", scale=scale)
        hte = row_hashes(d.X_test[cols], near=mode == "near", scale=scale) if len(d.X_test) else pd.Series([], dtype="uint64")
        internal = float(htr.duplicated(keep=False).mean())
        cross = float(hte.isin(htr.to_numpy()).mean()) if len(hte) else 0.0
        conflicts = 0
        if internal > 0:
            tmp = pd.DataFrame({"h": htr.to_numpy(), "y": d.y_train.to_numpy()})
            conflicts = int((tmp.groupby("h")["y"].nunique() > 1).sum())
        stats[mode] = {"train_internal_frac": round(internal, 4), "holdout_in_train_frac": round(cross, 4),
                       "conflicting_label_groups": conflicts}
    cross = max(stats["exact"]["holdout_in_train_frac"], stats["near"]["holdout_in_train_frac"])
    internal = max(stats["exact"]["train_internal_frac"], stats["near"]["train_internal_frac"])
    th = d.th
    if cross >= th.dup_cross_critical:
        sev = "critical"
    elif cross >= th.dup_cross_high:
        sev = "high"
    elif internal >= th.dup_internal_medium:
        sev = "medium"
    elif cross > 0 or internal > 0:
        sev = "low"
    else:
        sev = "none"
    msg = (f"{cross:.1%} of holdout rows also appear (exactly or nearly) in the training data; "
           f"{internal:.1%} of training rows have a duplicate inside the training data, so the same "
           f"record can land in both a CV training fold and its validation fold.")
    return [finding("duplicate_leakage", sev, msg, {**stats, "plan_dedupe": d.plan.get("dedupe", False)},
                    route="profiler", action={"type": "dedupe"})]


# ----------------------------------------------------------------------------- 4. preprocessing leakage
def check_preprocessing(d: AuditData) -> list[dict]:
    out = []
    # (a) structural: every evaluated pipeline must fit its transformers inside CV folds
    bad = [r["model"] for r in d.results
           if r.get("fit_scope") != "in_fold" or r.get("pipeline_steps", [])[:2] != ["features", "prep"]]
    if bad:
        out.append(finding("preprocessing_leakage", "critical",
                           f"Models {bad} were evaluated with preprocessing fit outside the CV folds.",
                           {"models": bad}, route="feature_engineering",
                           action={"type": "rebuild_pipeline"}))
    # (b) data: a numeric feature equal to the full-data target mean of some grouping column
    X = pd.concat([d.X_train, d.X_test])
    yv = pd.concat([d.y_train, d.y_test])
    n = len(X)
    num = [c for c in d.spec.get("numeric", []) if c in X.columns]
    sources = list(X.columns)  # the encoded source may itself be dropped (e.g. an entity key)
    targets = ([yv.astype(float)] if d.task != "multiclass"
               else [(yv == k).astype(float) for k in sorted(yv.unique())])
    src_keys = {}
    for c in sources:
        k = X[c].astype(str)
        nun = k.nunique()
        if 10 <= nun <= 0.5 * n:
            src_keys[c] = (k, nun)
    flagged = []
    for f in num:
        fv = pd.to_numeric(X[f], errors="coerce")
        f_nun = fv.nunique()
        # an encoding of a rare binary target can have only a handful of distinct values
        if f_nun < 3 or f_nun > 0.5 * n:
            continue
        for c, (k, nun) in src_keys.items():
            if c == f or nun < f_nun * 0.9:
                continue
            if fv.groupby(k.to_numpy()).nunique(dropna=False).max() > 1:
                continue
            best_corr = 0.0
            for t in targets:
                te = t.groupby(k.to_numpy()).transform("mean")
                ok = fv.notna().to_numpy()
                if ok.sum() > 10 and np.std(fv[ok]) > 0 and np.std(te[ok]) > 0:
                    best_corr = max(best_corr, float(np.corrcoef(fv[ok], te[ok])[0, 1]))
            if best_corr >= d.th.prep_corr:
                flagged.append((f, c, best_corr))
                break
    for f, c, corr in flagged:
        out.append(finding(
            "preprocessing_leakage", "critical",
            f"Column '{f}' is constant within groups of '{c}' and matches the target mean of those groups "
            f"computed on ALL rows (corr={corr:.3f}). It was likely target-encoded before the train/test "
            f"split, so it carries label information from the evaluation rows.",
            {"column": f, "source_column": c, "corr_with_full_data_target_mean": round(corr, 4)},
            columns=[f], route="feature_engineering", action={"type": "drop_columns", "columns": [f]},
        ))
    if not out:
        out.append(finding("preprocessing_leakage", "none",
                           "All imputers, scalers and encoders are fit inside CV folds (sklearn Pipeline; "
                           "target encoding is cross-fitted). No pre-computed target statistics found.",
                           {"pipelines_checked": len(d.results), "numeric_features_scanned": len(num)}))
    return out


# ----------------------------------------------------------------------------- 5. temporal leakage
def check_temporal(d: AuditData) -> list[dict]:
    cands = [c for c in d.profile.get("time_candidates", []) if c in d.X_train.columns]
    if not cands:
        return not_applicable("temporal_leakage", "no date or time column was detected.")
    if d.plan.get("split") == "time":
        return [finding("temporal_leakage", "none",
                        f"Time-ordered split on '{d.plan.get('time_col')}' is in use.", {"split": "time"})]
    best = d.best_result()
    if best is None or best["model"] not in d.pipelines:
        raise AuditCheckError("temporal check: no trained model is available to evaluate.")
    col = cands[0]
    pipe = d.pipelines[best["model"]]
    X, y = d.X_train, d.y_train
    key = time_order(X[col])
    if key.notna().mean() < 0.9:
        return not_applicable("temporal_leakage", f"column '{col}' could not be read as time for 90% of rows.")
    order = np.argsort(key.to_numpy(), kind="stable")
    cut = int(len(X) * 0.8)
    tr, te = order[:cut], order[cut:]
    s_time = _score_on_split(pipe, X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], d.metric)
    rand = []
    for s in range(3):
        strat = y if _clf(d.task) and y.value_counts().min() >= 2 else None
        a, b = train_test_split(np.arange(len(X)), test_size=0.2, random_state=d.seed + s, stratify=strat)
        rand.append(_score_on_split(pipe, X.iloc[a], y.iloc[a], X.iloc[b], y.iloc[b], d.metric))
    s_rand = float(np.mean(rand))
    if not (np.isfinite(s_time) and np.isfinite(s_rand)):
        raise AuditCheckError(f"the time or random split could not be scored (future {s_time}, random {s_rand}).")
    drop = (s_rand - s_time) / max(abs(s_rand), 1e-9)
    th = d.th
    sev = "high" if drop >= th.split_drop_high else "medium" if drop >= th.split_drop_medium else "none"
    note = ""
    if sev != "none" and d.plan.get("split") == "group":
        sev, note = "low", " The split was already corrected to a group split; consider a combined group+time split."
    return [finding(
        "temporal_leakage", sev,
        f"Data has time column '{col}'. Training on the past and testing on the future scores "
        f"{s_time:.3f} versus {s_rand:.3f} for random splits of the same size "
        f"(relative drop {drop:.1%}).{note}",
        {"time_column": col, "future_holdout_score": round(s_time, 4), "random_holdout_score": round(s_rand, 4),
         "relative_drop": round(drop, 4), "model": best["model"]},
        columns=[col], route="profiler", action={"type": "set_split", "strategy": "time", "column": col},
    )]


# ----------------------------------------------------------------------------- 6. CV scheme
def check_cv_scheme(d: AuditData) -> list[dict]:
    out = []
    th = d.th
    split = d.plan.get("split")
    if _clf(d.task):
        mr = d.profile.get("minority_ratio", 1.0)
        if mr < th.imbalance_ratio and split == "kfold":
            out.append(finding("cv_scheme", "medium",
                               f"Classes are imbalanced (minority/majority={mr:.2f}) but CV is not stratified.",
                               {"minority_ratio": mr, "split": split}, route="profiler",
                               action={"type": "set_split", "strategy": "stratified"}))
    groups = [g for g in d.profile.get("group_candidates", [])
              if g["column"] in d.X_train.columns and g["rows_per_group"] >= 1.2]
    best = d.best_result()
    if groups and split != "group" and best is not None and best["model"] in d.pipelines:
        g = max(groups, key=lambda g: g["rows_per_group"])
        col = g["column"]
        gk = d.X_train[col].astype(str)
        k = max(2, min(d.config.cv_folds, gk.nunique()))
        pipe = d.pipelines[best["model"]]
        s_grp = cv_score(pipe, d.X_train, d.y_train, GroupKFold(n_splits=k), d.metric, groups=gk)["cv_mean"]
        s_cur = best["cv_mean"]
        drop = (s_cur - s_grp) / max(abs(s_cur), 1e-9)
        sev = "high" if drop >= th.split_drop_high else "medium" if drop >= th.split_drop_medium else "low"
        note = ""
        if split == "time" and sev in ("medium", "high"):
            sev, note = "low", " The split was already corrected to a time split."
        out.append(finding(
            "cv_scheme", sev,
            f"Column '{col}' looks like an entity key ({g['n_groups']} groups, {g['rows_per_group']} rows each). "
            f"Holding out whole groups scores {s_grp:.3f} versus {s_cur:.3f} with the current split "
            f"(relative drop {drop:.1%}): rows of the same entity leak across folds.{note}",
            {"group_column": col, "group_cv_score": round(s_grp, 4), "current_cv_score": round(s_cur, 4),
             "relative_drop": round(drop, 4), "n_groups": g["n_groups"]},
            columns=[col], route="profiler", action={"type": "set_split", "strategy": "group", "column": col},
        ))
    if not out:
        out.append(finding("cv_scheme", "none", f"Validation scheme '{split}' fits the data structure.",
                           {"split": split, "minority_ratio": d.profile.get("minority_ratio")}))
    return out


# ----------------------------------------------------------------------------- 7. fitting
def check_fitting(d: AuditData) -> list[dict]:
    out = []
    th = d.th
    for r in d.results:
        if r["model"] == "dummy" or r.get("gap") is None:
            continue
        gap = r["gap"]
        sev = "high" if gap >= th.overfit_high else "medium" if gap >= th.overfit_medium else "none"
        if sev != "none":
            out.append(finding(
                "fitting", sev,
                f"{r['label']} scores {r['train_mean']:.3f} on training folds but {r['cv_mean']:.3f} on "
                f"validation folds (gap {gap:.3f}): it is overfitting.",
                {"train_score": round(r["train_mean"], 4), "cv_score": round(r["cv_mean"], 4), "gap": round(gap, 4)},
                scope="model", model=r["model"], route="training",
                action={"type": "regularize", "direction": 1}, title="Overfitting",
            ))
    best, dummy = d.best_result(), d.dummy_result()
    if best and dummy and np.isfinite(dummy["cv_mean"]):
        lift = best["cv_mean"] - dummy["cv_mean"]
        if lift < th.weak_lift:
            out.append(finding(
                "fitting", "medium",
                f"The best model ({best['cv_mean']:.3f}) barely beats the dummy baseline "
                f"({dummy['cv_mean']:.3f}): features are weak or the models underfit.",
                {"best_score": round(best["cv_mean"], 4), "baseline_score": round(dummy["cv_mean"], 4),
                 "lift": round(lift, 4)},
                route="feature_engineering", action={"type": "add_features"}, title="Underfitting / weak features",
            ))
    if not out:
        out.append(finding("fitting", "none", "No model shows a large train/validation gap and the best model "
                           "clearly beats the baseline.",
                           {"gaps": {r["model"]: round(r["gap"], 4) for r in d.results if r.get("gap") is not None}}))
    return out


ALL_CHECKS: list[tuple[str, Callable[[AuditData], list[dict]]]] = [
    ("target_leakage", check_target_leakage),
    ("duplicate_leakage", check_duplicates),
    ("preprocessing_leakage", check_preprocessing),
    ("temporal_leakage", check_temporal),
    ("cv_scheme", check_cv_scheme),
    ("distribution_shift", check_distribution_shift),
    ("fitting", check_fitting),
]


def run_checks(d: AuditData, on_check: Callable[[str, list[dict]], None] | None = None) -> list[dict]:
    findings: list[dict] = []
    for name, fn in ALL_CHECKS:
        try:
            res = fn(d)
        except Exception as exc:  # noqa: BLE001
            raise AuditCheckError(f"Audit check '{CHECK_TITLES[name]}' crashed: "
                                  f"{type(exc).__name__}: {exc}") from exc
        findings.extend(res)
        if on_check:
            on_check(name, res)
    for i, f in enumerate(findings):
        f["id"] = f"F{i + 1}"
    return findings
