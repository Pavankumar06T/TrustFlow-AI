"""Public benchmark datasets (downloaded once, cached as CSV in data/)."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from trustml.config import ROOT

DATA_DIR = ROOT / "data"

DATASETS: dict[str, dict] = {
    "adult": {"source": ("openml", 1590), "target": "class", "kind": "standard",
              "desc": "Census income > 50K (binary)"},
    "bank": {"source": ("openml", 1461), "target": "Class", "kind": "standard",
             "desc": "Bank marketing term-deposit subscription (binary, imbalanced)"},
    "credit_g": {"source": ("openml", 31), "target": "class", "kind": "standard",
                 "desc": "German credit risk (binary, small)"},
    "california": {"source": ("sklearn", "california"), "target": "MedHouseVal", "kind": "standard",
                   "desc": "California housing prices (regression)"},
    "electricity": {"source": ("openml", 151), "target": "class", "kind": "time",
                    "desc": "NSW electricity price direction (binary, time-ordered)"},
    "parkinsons": {"source": ("uci", "parkinsons"), "target": "total_UPDRS", "kind": "grouped",
                   "desc": "Parkinson's telemonitoring, 42 patients with repeated visits (regression, grouped)"},
}

PARKINSONS_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/telemonitoring/parkinsons_updrs.data",
    "https://archive.ics.uci.edu/static/public/189/parkinsons+telemonitoring.zip",
]


def _download(name: str, spec: dict) -> pd.DataFrame:
    kind, ref = spec["source"]
    if kind == "openml":
        from sklearn.datasets import fetch_openml

        try:
            bunch = fetch_openml(data_id=ref, as_frame=True, parser="auto", data_home=str(DATA_DIR / "openml"))
        except Exception:  # noqa: BLE001 - pandas ARFF parser fails on some files; liac-arff is robust
            bunch = fetch_openml(data_id=ref, as_frame=True, parser="liac-arff", data_home=str(DATA_DIR / "openml"))
        df = bunch.frame
        for c in df.columns:
            if isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype(object)
        return df
    if kind == "sklearn" and ref == "california":
        from sklearn.datasets import fetch_california_housing

        return fetch_california_housing(as_frame=True, data_home=str(DATA_DIR / "sklearn")).frame
    if kind == "uci" and ref == "parkinsons":
        last = None
        for url in PARKINSONS_URLS:
            try:
                raw = urllib.request.urlopen(url, timeout=60).read()
                if url.endswith(".zip"):
                    zf = zipfile.ZipFile(io.BytesIO(raw))
                    member = next(n for n in zf.namelist() if n.endswith(".data") or n.endswith(".csv"))
                    raw = zf.read(member)
                df = pd.read_csv(io.BytesIO(raw))
                # motor_UPDRS is a sub-score of the target: a real leak, removed for the clean version
                return df.drop(columns=["motor_UPDRS"])
            except Exception as exc:  # noqa: BLE001
                last = exc
        raise RuntimeError(f"Could not download Parkinson's dataset: {last}")
    raise ValueError(name)


def load(name: str, max_rows: int | None = None, seed: int = 0) -> tuple[pd.DataFrame, str, dict]:
    spec = DATASETS[name]
    path = DATA_DIR / f"{name}.csv"
    if path.exists():
        df = pd.read_csv(path, low_memory=False)
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df = _download(name, spec)
        df.to_csv(path, index=False)
        df = pd.read_csv(path, low_memory=False)
    target = spec["target"]
    df = df[df[target].notna()].reset_index(drop=True)
    if max_rows and len(df) > max_rows:
        if spec["kind"] == "grouped":
            key = df["subject#"].astype(str)
            subjects = key.drop_duplicates().sample(frac=1.0, random_state=seed)
            sizes = key.value_counts()
            keep, total = [], 0
            for s in subjects:
                if total >= max_rows:
                    break
                keep.append(s)
                total += int(sizes[s])
            df = df[key.isin(keep)]
        else:
            df = df.sample(n=max_rows, random_state=seed).sort_index()
        df = df.reset_index(drop=True)
    return df, target, spec
