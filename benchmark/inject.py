"""Seeded-failure injection. Each injector returns the corrupted frame and the ground truth.

- target_leakage:        a noisy copy of the label under a neutral column name
- duplicates:            30% of rows duplicated (half exact, half near-duplicates)
- preprocessing_leakage: a high-cardinality column target-encoded on ALL rows
                         (i.e. before the train/test split)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VARIANTS = ["clean", "target_leakage", "duplicates", "preprocessing_leakage"]

# Which audit checks count as detecting each failure
DETECTING_CHECKS = {
    "target_leakage": {"target_leakage"},
    "duplicates": {"duplicate_leakage"},
    "preprocessing_leakage": {"preprocessing_leakage", "target_leakage"},
}
LEAKAGE_CHECKS = {"target_leakage", "duplicate_leakage", "preprocessing_leakage"}


def _y_numeric(y: pd.Series, task: str) -> pd.Series:
    if task == "regression":
        return pd.to_numeric(y, errors="coerce").astype(float)
    classes = sorted(y.unique().tolist(), key=str)
    if task == "binary":
        return y.map({c: i for i, c in enumerate(classes)}).astype(float)
    top = y.value_counts().index[0]
    return (y == top).astype(float)


def target_leakage(df: pd.DataFrame, target: str, task: str, rng: np.random.Generator):
    y = _y_numeric(df[target], task)
    if task == "regression":
        leak = y + rng.normal(0, 0.1 * y.std(), len(y))
    else:
        flip = rng.random(len(y)) < 0.03
        noisy = np.where(flip, 1 - y, y)
        leak = noisy + rng.normal(0, 0.15, len(y))
    out = df.copy()
    col = "f_aux_17"
    out[col] = np.round(leak, 4)
    return out, {"failure": "target_leakage", "columns": [col]}


def duplicates(df: pd.DataFrame, target: str, task: str, rng: np.random.Generator, frac: float = 0.3):
    n = len(df)
    idx = rng.choice(n, size=int(n * frac), replace=False)
    dup = df.iloc[idx].copy()
    near = rng.random(len(dup)) < 0.5
    num = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])
           and not pd.api.types.is_bool_dtype(df[c]) and not pd.api.types.is_integer_dtype(df[c])]
    for c in num:
        sd = float(df[c].std() or 0.0)
        noise = rng.normal(0, 1e-4 * sd, len(dup)) if sd > 0 else 0.0
        dup.loc[near, c] = dup.loc[near, c] + (noise[near] if sd > 0 else 0.0)
    out = pd.concat([df, dup]).sort_index(kind="stable").reset_index(drop=True)
    return out, {"failure": "duplicates", "columns": [], "n_added": int(len(dup))}


def preprocessing_leakage(df: pd.DataFrame, target: str, task: str, rng: np.random.Generator):
    out = df.copy()
    n = len(df)
    y = _y_numeric(df[target], task)
    src = None
    for c in df.columns:
        if c == target or pd.api.types.is_numeric_dtype(df[c]):
            continue
        if 30 <= df[c].nunique() <= n / 3:
            src = c
            break
    added = []
    if src is None:
        num = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 50]
        base = max(num, key=lambda c: abs(np.corrcoef(df[c].fillna(df[c].median()), y)[0, 1])) if num else None
        if base is None:
            raise ValueError("no column to bucket")
        src = f"{base}_bucket"
        out[src] = "b" + pd.qcut(df[base].rank(method="first"), q=max(10, n // 8), labels=False).astype(str)
        added.append(src)
    col = f"{src}_te"
    out[col] = y.groupby(out[src].astype(str)).transform("mean").round(6)
    added.append(col)
    return out, {"failure": "preprocessing_leakage", "columns": [col], "source": src, "added": added}


def inject(df: pd.DataFrame, target: str, task: str, variant: str, seed: int):
    rng = np.random.default_rng(1000 + seed)
    if variant == "clean":
        return df.copy(), {"failure": "clean", "columns": []}
    fn = {"target_leakage": target_leakage, "duplicates": duplicates,
          "preprocessing_leakage": preprocessing_leakage}[variant]
    return fn(df, target, task, rng)
