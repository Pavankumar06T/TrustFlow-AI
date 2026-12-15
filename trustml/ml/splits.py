"""Holdout and cross-validation splitting according to the plan."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from trustml.ml.preprocessing import parse_datetime

METRIC_BY_TASK = {"binary": "roc_auc", "multiclass": "f1_macro", "regression": "r2"}


def time_order(series: pd.Series) -> pd.Series:
    """Sortable key for a time column (datetime-like string or numeric)."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return parse_datetime(series)


def holdout_split(df: pd.DataFrame, y: pd.Series, plan: dict, test_size: float, seed: int,
                  task: str) -> tuple[np.ndarray, np.ndarray]:
    """Return positional train / test indices."""
    n = len(df)
    idx = np.arange(n)
    split = plan.get("split")
    if split == "time" and plan.get("time_col") in df.columns:
        order = np.argsort(time_order(df[plan["time_col"]]).to_numpy(), kind="stable")
        cut = int(round(n * (1 - test_size)))
        return order[:cut], order[cut:]
    if split == "group" and plan.get("group_col") in df.columns:
        groups = df[plan["group_col"]].astype(str).to_numpy()
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, te = next(gss.split(idx, groups=groups))
        return tr, te
    stratify = None
    if task in ("binary", "multiclass"):
        counts = y.value_counts()
        if counts.min() >= 2:
            stratify = y
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=stratify)
    return np.sort(tr), np.sort(te)


def make_cv(plan: dict, task: str, n_splits: int, seed: int, y: pd.Series,
            groups: pd.Series | None = None):
    split = plan.get("split")
    if split == "time":
        return TimeSeriesSplit(n_splits=n_splits)
    if split == "group" and groups is not None:
        k = max(2, min(n_splits, groups.nunique()))
        if task in ("binary", "multiclass"):
            return StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        return GroupKFold(n_splits=k)
    if task in ("binary", "multiclass"):
        min_count = int(y.value_counts().min())
        k = max(2, min(n_splits, min_count))
        if min_count >= 2:
            return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def cv_description(cv) -> str:
    return f"{type(cv).__name__}(n_splits={getattr(cv, 'n_splits', '?')})"
