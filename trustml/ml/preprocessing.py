"""Leak-safe preprocessing.

Everything that learns statistics (imputers, scalers, encoders) sits inside one
sklearn Pipeline, so cross-validation fits it on training folds only.
`FeatureGenerator` is stateless (no fitted statistics), so it cannot leak either.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

MISSING = "__missing__"

# Safe feature recipes the LLM / rules may choose from (never arbitrary code).
FEATURE_MENU = {
    "log1p": "log(1 + x) of a non-negative skewed numeric column: {'op':'log1p','col':c}",
    "ratio": "a / b of two numeric columns: {'op':'ratio','a':a,'b':b}",
    "product": "a * b of two numeric columns: {'op':'product','a':a,'b':b}",
    "diff": "a - b of two numeric columns: {'op':'diff','a':a,'b':b}",
}


def recipe_name(r: dict) -> str:
    if r["op"] == "log1p":
        return f"log1p_{r['col']}"
    sym = {"ratio": "div", "product": "x", "diff": "minus"}[r["op"]]
    return f"{r['a']}_{sym}_{r['b']}"


def parse_datetime(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    return pd.to_datetime(s, errors="coerce", format="mixed")


class FeatureGenerator(BaseEstimator, TransformerMixin):
    """Selects the used columns, normalises types, expands dates and adds
    engineered features. Stateless: `fit` learns nothing."""

    def __init__(self, numeric=(), categorical=(), high_card=(), datetime=(), engineered=()):
        self.numeric = numeric
        self.categorical = categorical
        self.high_card = high_card
        self.datetime = datetime
        self.engineered = engineered

    def fit(self, X, y=None):
        return self

    def output_groups(self) -> tuple[list[str], list[str], list[str]]:
        num = list(self.numeric)
        for c in self.datetime:
            num += [f"{c}__year", f"{c}__month", f"{c}__day", f"{c}__dow", f"{c}__hour"]
        num += [recipe_name(r) for r in self.engineered]
        return num, list(self.categorical), list(self.high_card)

    def transform(self, X):
        out: dict[str, Any] = {}
        for c in self.numeric:
            out[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        for c in list(self.categorical) + list(self.high_card):
            s = X[c]
            out[c] = s.astype(object).where(s.notna(), MISSING).astype(str)
        for c in self.datetime:
            d = parse_datetime(X[c])
            out[f"{c}__year"] = d.dt.year.astype(float)
            out[f"{c}__month"] = d.dt.month.astype(float)
            out[f"{c}__day"] = d.dt.day.astype(float)
            out[f"{c}__dow"] = d.dt.dayofweek.astype(float)
            out[f"{c}__hour"] = d.dt.hour.astype(float)
        for r in self.engineered:
            name = recipe_name(r)
            if r["op"] == "log1p":
                v = pd.to_numeric(X[r["col"]], errors="coerce").astype(float)
                out[name] = np.log1p(v.clip(lower=0))
            else:
                a = pd.to_numeric(X[r["a"]], errors="coerce").astype(float)
                b = pd.to_numeric(X[r["b"]], errors="coerce").astype(float)
                if r["op"] == "ratio":
                    out[name] = a / b.where(b.abs() > 1e-12)
                elif r["op"] == "product":
                    out[name] = a * b
                else:
                    out[name] = a - b
        return pd.DataFrame(out, index=X.index)


def make_preprocessor(spec: dict, seed: int = 0) -> list[tuple[str, Any]]:
    """Return the (name, transformer) steps that precede the model."""
    fg = FeatureGenerator(
        numeric=tuple(spec.get("numeric", [])),
        categorical=tuple(spec.get("categorical", [])),
        high_card=tuple(spec.get("high_card", [])),
        datetime=tuple(spec.get("datetime", [])),
        engineered=tuple(spec.get("engineered", [])),
    )
    num, cat, hc = fg.output_groups()
    transformers = []
    if num:
        transformers.append((
            "num",
            Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
            num,
        ))
    if cat:
        transformers.append((
            "cat",
            OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5,
                          max_categories=30, sparse_output=False),
            cat,
        ))
    if hc:
        transformers.append(("hc", TargetEncoder(random_state=seed), hc))
    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
    return [("features", fg), ("prep", ct)]


def make_pipeline(spec: dict, estimator, seed: int = 0) -> Pipeline:
    return Pipeline(make_preprocessor(spec, seed) + [("model", estimator)])


def used_columns(spec: dict) -> list[str]:
    cols = list(spec.get("numeric", [])) + list(spec.get("categorical", [])) \
        + list(spec.get("high_card", [])) + list(spec.get("datetime", []))
    return list(dict.fromkeys(cols))


def single_column_spec(spec: dict, col: str) -> dict:
    """A spec using only one original column (for single-feature leakage tests)."""
    out = {"numeric": [], "categorical": [], "high_card": [], "datetime": [], "engineered": []}
    for key in ("numeric", "categorical", "high_card", "datetime"):
        if col in spec.get(key, []):
            out[key] = [col]
    return out


def original_column(transformed: str, spec: dict) -> str:
    """Map a transformed feature name (e.g. 'cat__sex_Male') back to its source column."""
    name = transformed.split("__", 1)[1] if "__" in transformed else transformed
    candidates = used_columns(spec) + [recipe_name(r) for r in spec.get("engineered", [])]
    best = name
    best_len = -1
    for c in candidates:
        if (name == c or name.startswith(c + "_") or name.startswith(c + "__")) and len(c) > best_len:
            best, best_len = c, len(c)
    return best
