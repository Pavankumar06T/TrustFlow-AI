"""Trust-Adjusted Score: TAS = CV metric - lambda * sum(severity weights).
A critical finding rejects the model regardless of its metric."""
from __future__ import annotations

import math

from trustml.config import SEVERITY_WEIGHTS


def leaderboard(results: list[dict], findings: list[dict], lam: float) -> list[dict]:
    dataset = [f for f in findings if f["scope"] == "dataset"]
    ds_pen = sum(SEVERITY_WEIGHTS[f["severity"]] for f in dataset)
    ds_crit = [f["id"] for f in dataset if f["severity"] == "critical"]
    rows = []
    for r in results:
        own = [f for f in findings if f["scope"] == "model" and f.get("model") == r["model"]]
        pen = ds_pen + sum(SEVERITY_WEIGHTS[f["severity"]] for f in own)
        crit = ds_crit + [f["id"] for f in own if f["severity"] == "critical"]
        cv = r.get("cv_mean", float("nan"))
        tas = cv - lam * pen if cv is not None and math.isfinite(cv) else float("nan")
        rows.append({
            "model": r["model"],
            "label": r["label"],
            "cv_mean": cv,
            "cv_std": r.get("cv_std"),
            "train_mean": r.get("train_mean"),
            "penalty": round(pen, 4),
            "tas": tas,
            "rejected": bool(crit),
            "rejected_by": crit,
        })
    rows.sort(key=lambda x: (x["rejected"], -(x["tas"] if math.isfinite(x["tas"]) else -1e9)))
    for i, row in enumerate(rows):
        row["rank"] = i + 1
    return rows


def pick_best(rows: list[dict], allow_rejected: bool = False) -> str | None:
    ok = [r for r in rows if r["model"] != "dummy" and math.isfinite(r["tas"])
          and (allow_rejected or not r["rejected"])]
    if not ok:
        return None
    return max(ok, key=lambda r: r["tas"])["model"]
