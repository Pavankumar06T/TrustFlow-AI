"""Deterministic dataset profiling: task type, column roles, data-quality facts."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from trustml.ml.preprocessing import parse_datetime

ID_NAME = re.compile(r"(^id$|_id$|^id_|uuid|guid|^index$|^unnamed: ?0$|^row_?id$|^record)", re.I)
GROUP_NAME = re.compile(
    r"(id$|_id|nbr|_no$|number|user|customer|client|patient|subject|person|member|group|account|"
    r"session|store|shop|entity|household|player|device|site|hospital|school|family|#)", re.I)
TIME_NAME = re.compile(r"(date|time|timestamp|datetime|^dt$|_dt$|^ts$)", re.I)

HIGH_CARD = 30  # categorical columns with more levels use target encoding


def detect_task(y: pd.Series) -> str:
    y = y.dropna()
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "binary" if y.nunique() <= 2 else "multiclass"
    n_unique = y.nunique()
    is_int = np.all(np.isclose(y.to_numpy(dtype=float), np.round(y.to_numpy(dtype=float))))
    if n_unique <= 2:
        return "binary"
    if is_int and n_unique <= 20 and n_unique / max(len(y), 1) < 0.05:
        return "multiclass"
    return "regression"


def _looks_datetime(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return False
    sample = s.dropna().astype(str).head(200)
    if sample.empty or sample.str.len().median() < 6:
        return False
    if not sample.str.contains(r"\d", regex=True).mean() > 0.9:
        return False
    parsed = parse_datetime(sample)
    return parsed.notna().mean() > 0.9


def column_roles(df: pd.DataFrame, target: str) -> list[dict]:
    rows = []
    n = len(df)
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        nun = int(s.nunique(dropna=True))
        uratio = nun / max(n, 1)
        miss = float(s.isna().mean())
        info: dict = {"name": c, "dtype": str(s.dtype), "n_unique": nun,
                      "unique_ratio": round(uratio, 4), "missing": round(miss, 4)}
        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if nun <= 1:
            role = "constant"
        elif _looks_datetime(s):
            role = "datetime"
        elif is_num:
            is_int = pd.api.types.is_integer_dtype(s) or (
                s.dropna().size > 0 and np.all(np.mod(s.dropna().to_numpy(dtype=float), 1) == 0))
            monotonic = s.dropna().is_monotonic_increasing and uratio > 0.99
            if is_int and ((ID_NAME.search(str(c)) and uratio > 0.5) or monotonic):
                role = "id_like"
            else:
                role = "numeric"
            desc = s.describe()
            info["stats"] = {k: float(desc[k]) for k in ("mean", "std", "min", "max") if k in desc}
            vals = s.dropna().to_numpy(dtype=float)
            if vals.size > 3 and np.std(vals) > 0:
                q1, q3 = np.percentile(vals, [25, 75])
                iqr = q3 - q1
                info["outlier_frac"] = float(np.mean((vals < q1 - 3 * iqr) | (vals > q3 + 3 * iqr))) if iqr > 0 else 0.0
                info["skew"] = float(pd.Series(vals).skew())
        else:
            str_s = s.dropna().astype(str)
            avg_len = float(str_s.str.len().mean()) if len(str_s) else 0.0
            if uratio > 0.95 and (ID_NAME.search(str(c)) or avg_len < 40):
                role = "id_like"
            elif avg_len > 40 and uratio > 0.5:
                role = "text"
            elif nun > HIGH_CARD:
                role = "high_card"
            else:
                role = "categorical"
            info["top_values"] = s.astype(str).value_counts().head(5).to_dict()
        info["role"] = role
        rows.append(info)
    return rows


def group_candidates(df: pd.DataFrame, target: str, roles: list[dict]) -> list[dict]:
    """Entity-key columns whose values repeat across rows (patients, users, stores...)."""
    n = len(df)
    out = []
    for r in roles:
        c = r["name"]
        if r["role"] in ("constant", "datetime", "text"):
            continue
        if not GROUP_NAME.search(str(c)):
            continue
        nun = r["n_unique"]
        if nun < 10 or nun > 0.9 * n:
            continue
        if r["role"] == "numeric" and not pd.api.types.is_integer_dtype(df[c]):
            continue
        out.append({"column": c, "n_groups": int(nun), "rows_per_group": round(n / nun, 2)})
    return sorted(out, key=lambda d: d["n_groups"])


def time_candidates(df: pd.DataFrame, roles: list[dict]) -> list[str]:
    out = []
    for r in roles:
        if r["role"] == "datetime":
            out.append(r["name"])
        elif r["role"] in ("numeric", "id_like") and TIME_NAME.search(str(r["name"])) and r["n_unique"] >= 20:
            out.append(r["name"])
    return out


def row_hashes(X: pd.DataFrame, near: bool = False, scale: pd.Series | None = None) -> pd.Series:
    """Hash rows of the feature matrix. `near=True` rounds numeric columns to
    0.01 standard deviations so tiny perturbations still collide."""
    Z = X.copy()
    for c in Z.columns:
        s = Z[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            if near:
                sd = float(scale[c]) if scale is not None and c in scale else float(s.std() or 1.0)
                sd = sd if sd > 0 else 1.0
                Z[c] = np.round(s.astype(float) / (0.01 * sd)).astype("float64")
            else:
                Z[c] = s.astype("float64")
        else:
            Z[c] = s.astype(object).where(s.notna(), "__nan__").astype(str).str.strip().str.lower() if near \
                else s.astype(object).where(s.notna(), "__nan__").astype(str)
    return pd.util.hash_pandas_object(Z, index=False)


def profile_dataframe(df: pd.DataFrame, target: str) -> dict:
    y = df[target]
    task = detect_task(y)
    roles = column_roles(df, target)
    feats = [r["name"] for r in roles]
    prof: dict = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1] - 1),
        "target": target,
        "task": task,
        "target_missing": int(y.isna().sum()),
        "columns": roles,
        "missing_cells_frac": float(df[feats].isna().mean().mean()) if feats else 0.0,
    }
    if task in ("binary", "multiclass"):
        vc = y.value_counts(normalize=True)
        prof["n_classes"] = int(vc.size)
        prof["class_balance"] = {str(k): round(float(v), 4) for k, v in vc.items()}
        prof["minority_ratio"] = round(float(vc.min() / vc.max()), 4)
    else:
        prof["target_stats"] = {k: float(v) for k, v in y.describe().items() if k != "count"}
        prof["target_skew"] = float(y.skew())
    hashes = row_hashes(df[feats]) if feats else pd.Series([], dtype="uint64")
    dup = hashes.duplicated(keep="first")
    prof["duplicate_rows"] = int(dup.sum())
    prof["duplicate_frac"] = round(float(dup.mean()), 4) if len(dup) else 0.0
    prof["id_like"] = [r["name"] for r in roles if r["role"] == "id_like"]
    prof["constant"] = [r["name"] for r in roles if r["role"] == "constant"]
    prof["text"] = [r["name"] for r in roles if r["role"] == "text"]
    prof["datetime"] = [r["name"] for r in roles if r["role"] == "datetime"]
    prof["high_missing"] = [r["name"] for r in roles if r["missing"] > 0.5]
    prof["group_candidates"] = group_candidates(df, target, roles)
    prof["time_candidates"] = time_candidates(df, roles)
    warnings = []
    if prof["duplicate_rows"]:
        warnings.append(f"{prof['duplicate_rows']} duplicate feature rows ({prof['duplicate_frac']:.1%}).")
    if prof.get("minority_ratio") is not None and prof["minority_ratio"] < 0.25:
        warnings.append(f"Class imbalance: minority/majority ratio {prof['minority_ratio']:.2f}.")
    if prof["group_candidates"]:
        g = prof["group_candidates"][0]
        warnings.append(f"Possible entity key '{g['column']}' ({g['n_groups']} groups, "
                        f"{g['rows_per_group']} rows/group): rows may not be independent.")
    if prof["time_candidates"]:
        warnings.append(f"Time-like column(s) {prof['time_candidates']}: data may be time-ordered.")
    if prof["high_missing"]:
        warnings.append(f"Columns with >50% missing: {prof['high_missing']}.")
    prof["warnings"] = warnings
    return prof
