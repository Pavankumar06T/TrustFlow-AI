"""Cross-validation and Optuna (TPE) hyperparameter search for one candidate."""
from __future__ import annotations

import time
import warnings

import numpy as np
import optuna
from sklearn.base import clone
from sklearn.model_selection import cross_val_score, cross_validate

from trustml.ml.models import FAMILIES, display_label
from trustml.ml.preprocessing import make_pipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_pipeline(family: str, task: str, params: dict, spec: dict, seed: int, n_jobs: int):
    est = FAMILIES[family].make(task, params, seed, n_jobs)
    return make_pipeline(spec, est, seed)


def cv_score(pipeline, X, y, cv, metric, groups=None, train_score=False) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = cross_validate(clone(pipeline), X, y, groups=groups, cv=cv, scoring=metric,
                             return_train_score=train_score, error_score="raise")
    test = np.asarray(res["test_score"], dtype=float)
    out = {"cv_mean": float(np.nanmean(test)) if np.isfinite(test).any() else float("nan"),
           "cv_std": float(np.nanstd(test)) if np.isfinite(test).any() else float("nan"),
           "cv_scores": [None if not np.isfinite(v) else round(float(v), 5) for v in test]}
    if train_score:
        tr = np.asarray(res["train_score"], dtype=float)
        out["train_mean"] = float(np.nanmean(tr)) if np.isfinite(tr).any() else float("nan")
    return out


def tune_and_evaluate(family: str, task: str, metric: str, spec: dict, X, y, cv, groups,
                      n_trials: int, timeout: int, reg_level: int, seed: int, n_jobs: int,
                      should_stop=None) -> tuple[dict, object]:
    """Tune with Optuna, then cross-validate the best params. Returns (result, unfitted pipeline).
    `should_stop()` is polled after every trial so a user can stop a long search."""
    fam = FAMILIES[family]
    start = time.time()
    params = fam.defaults(task)
    trials_done = 0
    if family != "dummy" and n_trials > 0:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))

        def objective(trial):
            p = {**fam.defaults(task), **fam.space(trial, task, reg_level)}
            pipe = build_pipeline(family, task, p, spec, seed, n_jobs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = cross_val_score(pipe, X, y, groups=groups, cv=cv, scoring=metric, error_score="raise")
            m = float(np.nanmean(s)) if np.isfinite(s).any() else float("-inf")
            return m

        callbacks = [lambda st, tr: st.stop() if should_stop() else None] if should_stop else None
        study.optimize(objective, n_trials=n_trials, timeout=timeout, catch=(), callbacks=callbacks)
        trials_done = len(study.trials)
        completed = [t for t in study.trials if t.value is not None and np.isfinite(t.value)]
        if completed:
            params = {**fam.defaults(task), **study.best_params}

    pipe = build_pipeline(family, task, params, spec, seed, n_jobs)
    scores = cv_score(pipe, X, y, cv, metric, groups=groups, train_score=True)
    return {
        "model": family,
        "label": display_label(family, task),
        "params": params,
        **scores,
        "gap": (scores["train_mean"] - scores["cv_mean"])
        if np.isfinite(scores.get("train_mean", np.nan)) and np.isfinite(scores["cv_mean"]) else None,
        "n_trials": trials_done,
        "seconds": round(time.time() - start, 2),
        "fit_scope": "in_fold",
        "pipeline_steps": [name for name, _ in pipe.steps],
        "reg_level": reg_level,
    }, pipe
