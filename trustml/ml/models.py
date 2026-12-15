"""Model library: estimators and Optuna search spaces per family.

`reg_level` shifts search spaces toward more (+) or less (-) regularisation; the
Orchestrator raises it when the Auditor reports overfitting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge

try:
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:  # pragma: no cover
    XGBClassifier = XGBRegressor = None
try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except ImportError:  # pragma: no cover
    LGBMClassifier = LGBMRegressor = None


def _clf(task: str) -> bool:
    return task in ("binary", "multiclass")


@dataclass
class Family:
    name: str
    label: str
    kind: str                      # baseline | linear | bagging | boosting
    make: Callable[[str, dict, int, int], Any]
    space: Callable[[Any, str, int], dict]
    defaults: Callable[[str], dict]
    available: bool = True


# ---------------------------------------------------------------- dummy
def _dummy_make(task, p, seed, n_jobs):
    return DummyClassifier(strategy="prior") if _clf(task) else DummyRegressor(strategy="mean")


# ---------------------------------------------------------------- linear
def _linear_make(task, p, seed, n_jobs):
    if _clf(task):
        return LogisticRegression(C=p.get("C", 1.0), max_iter=3000, random_state=seed)
    return Ridge(alpha=p.get("alpha", 1.0), random_state=seed)


def _linear_space(trial, task, r):
    if _clf(task):
        hi = 10.0 / (10 ** max(r, 0)) * (10 ** max(-r, 0))
        return {"C": trial.suggest_float("C", 1e-3, hi, log=True)}
    lo = 1e-3 * (10 ** max(r, 0))
    return {"alpha": trial.suggest_float("alpha", lo, 100.0 * (10 ** max(r, 0)), log=True)}


def _linear_defaults(task):
    return {"C": 1.0} if _clf(task) else {"alpha": 1.0}


# ---------------------------------------------------------------- forests
def _forest_make(cls_c, cls_r):
    def make(task, p, seed, n_jobs):
        cls = cls_c if _clf(task) else cls_r
        return cls(
            n_estimators=p.get("n_estimators", 200),
            max_depth=p.get("max_depth"),
            min_samples_leaf=p.get("min_samples_leaf", 1),
            max_features=p.get("max_features", "sqrt" if _clf(task) else 1.0),
            random_state=seed,
            n_jobs=n_jobs,
        )
    return make


def _forest_space(trial, task, r):
    depth_hi = max(4, 24 - 6 * r)
    leaf_lo = max(1, 1 + 4 * r)
    depth = trial.suggest_int("max_depth", 3, depth_hi)
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
        "max_depth": depth,
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", leaf_lo, leaf_lo + 20),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5, 1.0]),
    }


def _forest_defaults(task):
    return {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1,
            "max_features": "sqrt" if _clf(task) else 1.0}


# ---------------------------------------------------------------- xgboost
def _xgb_make(task, p, seed, n_jobs):
    cls = XGBClassifier if _clf(task) else XGBRegressor
    return cls(
        n_estimators=p.get("n_estimators", 300),
        learning_rate=p.get("learning_rate", 0.1),
        max_depth=p.get("max_depth", 6),
        subsample=p.get("subsample", 1.0),
        colsample_bytree=p.get("colsample_bytree", 1.0),
        reg_lambda=p.get("reg_lambda", 1.0),
        min_child_weight=p.get("min_child_weight", 1.0),
        tree_method="hist",
        random_state=seed,
        n_jobs=n_jobs,
        verbosity=0,
    )


def _boost_space(trial, task, r):
    depth_hi = max(3, 10 - 2 * r)
    lam_lo = 1e-3 * (10 ** max(r, 0))
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, depth_hi),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", lam_lo, 10.0 * (10 ** max(r, 0)), log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0 + 4 * max(r, 0), 20.0 + 10 * max(r, 0), log=True),
    }


def _xgb_defaults(task):
    return {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6, "subsample": 1.0,
            "colsample_bytree": 1.0, "reg_lambda": 1.0, "min_child_weight": 1.0}


# ---------------------------------------------------------------- lightgbm
def _lgbm_make(task, p, seed, n_jobs):
    cls = LGBMClassifier if _clf(task) else LGBMRegressor
    return cls(
        n_estimators=p.get("n_estimators", 300),
        learning_rate=p.get("learning_rate", 0.1),
        num_leaves=p.get("num_leaves", 31),
        min_child_samples=p.get("min_child_samples", 20),
        subsample=p.get("subsample", 1.0),
        subsample_freq=1 if p.get("subsample", 1.0) < 1.0 else 0,
        colsample_bytree=p.get("colsample_bytree", 1.0),
        reg_lambda=p.get("reg_lambda", 0.0),
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
    )


def _lgbm_space(trial, task, r):
    leaves_hi = max(8, 128 // (2 ** max(r, 0)))
    mcs_lo = 5 * (1 + max(r, 0) * 3)
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, leaves_hi),
        "min_child_samples": trial.suggest_int("min_child_samples", mcs_lo, mcs_lo + 95),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3 * (10 ** max(r, 0)), 10.0 * (10 ** max(r, 0)), log=True),
    }


def _lgbm_defaults(task):
    return {"n_estimators": 300, "learning_rate": 0.1, "num_leaves": 31, "min_child_samples": 20,
            "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 0.0}


# ---------------------------------------------------------------- hist gradient boosting
def _hgb_make(task, p, seed, n_jobs):
    cls = HistGradientBoostingClassifier if _clf(task) else HistGradientBoostingRegressor
    return cls(
        max_iter=p.get("max_iter", 200),
        learning_rate=p.get("learning_rate", 0.1),
        max_leaf_nodes=p.get("max_leaf_nodes", 31),
        min_samples_leaf=p.get("min_samples_leaf", 20),
        l2_regularization=p.get("l2_regularization", 0.0),
        random_state=seed,
    )


def _hgb_space(trial, task, r):
    return {
        "max_iter": trial.suggest_int("max_iter", 100, 400, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, max(8, 64 // (2 ** max(r, 0)))),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10 * (1 + max(r, 0)), 100),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 10.0, log=True),
    }


def _hgb_defaults(task):
    return {"max_iter": 200, "learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 20,
            "l2_regularization": 0.0}


FAMILIES: dict[str, Family] = {
    "dummy": Family("dummy", "Dummy baseline", "baseline", _dummy_make, lambda t, k, r: {}, lambda k: {}),
    "linear": Family("linear", "Logistic / Ridge regression", "linear", _linear_make, _linear_space, _linear_defaults),
    "random_forest": Family("random_forest", "Random Forest", "bagging",
                            _forest_make(RandomForestClassifier, RandomForestRegressor), _forest_space, _forest_defaults),
    "extra_trees": Family("extra_trees", "Extra Trees", "bagging",
                          _forest_make(ExtraTreesClassifier, ExtraTreesRegressor), _forest_space, _forest_defaults),
    "xgboost": Family("xgboost", "XGBoost", "boosting", _xgb_make, _boost_space, _xgb_defaults,
                      available=XGBClassifier is not None),
    "lightgbm": Family("lightgbm", "LightGBM", "boosting", _lgbm_make, _lgbm_space, _lgbm_defaults,
                       available=LGBMClassifier is not None),
    "hist_gb": Family("hist_gb", "HistGradientBoosting", "boosting", _hgb_make, _hgb_space, _hgb_defaults),
}

TREE_FAMILIES = {"random_forest", "extra_trees", "xgboost", "lightgbm", "hist_gb"}


def display_label(family: str, task: str | None) -> str:
    """Human name of a family for this task ("Logistic regression" vs "Ridge regression")."""
    if family == "linear":
        return "Ridge regression" if task == "regression" else "Logistic regression"
    return FAMILIES[family].label


def selectable_families(excluded: list[str] | None = None) -> list[str]:
    excluded = set(excluded or [])
    return [n for n, f in FAMILIES.items() if n != "dummy" and f.available and n not in excluded]
