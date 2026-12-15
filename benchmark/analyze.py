"""Aggregate benchmark results into tables (markdown + CSV) and charts.

    python -m benchmark.analyze [--out results/benchmark]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.inject import DETECTING_CHECKS, LEAKAGE_CHECKS
from trustml.config import ROOT

FAILURES = ["target_leakage", "duplicates", "preprocessing_leakage"]
SERIES_COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3 (validated all-pairs)
SYSTEM_ORDER = ["trustml", "trustml_no_replan", "trustml_no_auditor", "linear_pipeline", "single_llm", "flaml", "autogluon"]
BASELINE = {"roc_auc": 0.5, "r2": 0.0}  # score of a constant predictor; inflation is undefined below it


AGENT_SYSTEMS = {"trustml", "trustml_no_replan", "trustml_no_auditor", "linear_pipeline"}


def load_results(out: Path) -> pd.DataFrame:
    """Agent-based systems run without the LLM are labelled '(no LLM)' so they can never be mistaken
    for the full system. (Results written before the llm flag existed were all produced without it.)"""
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["llm"] = df["llm"].fillna(False).astype(bool) if "llm" in df else False
    df["base_system"] = df["system"]
    df["system"] = [f"{s} (no LLM)" if s in AGENT_SYSTEMS and not llm else s
                    for s, llm in zip(df["system"], df["llm"])]
    df = df.drop_duplicates(subset=["dataset", "variant", "seed", "system"], keep="last")
    return df


def ordered_systems(names) -> list[str]:
    def key(n: str):
        base = n.split(" (")[0]
        return (SYSTEM_ORDER.index(base) if base in SYSTEM_ORDER else 99, n)
    return sorted(set(names), key=key)


def _alarm_matches(alarm: dict, truth: dict) -> bool:
    f = truth.get("failure")
    if f not in DETECTING_CHECKS:
        return False
    if alarm["check"] == "llm_warning":
        text = (alarm.get("issue") or "").lower()
        if f == "duplicates":
            return "duplic" in text
        return bool(set(alarm.get("columns") or []) & set(truth.get("columns") or []))
    if alarm["check"] not in DETECTING_CHECKS[f]:
        return False
    return f == "duplicates" or bool(set(alarm.get("columns") or []) & set(truth.get("columns") or []))


def detection_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, r in df.iterrows():
        if r.get("status") in ("error", "skipped", "failed"):
            continue
        alarms = [a for a in (r.get("detected") or []) if isinstance(a, dict)]
        leak_alarms = [a for a in alarms if a["check"] in LEAKAGE_CHECKS or a["check"] == "llm_warning"]
        truth = r["truth"] if isinstance(r.get("truth"), dict) else {}
        tp = [a for a in leak_alarms if _alarm_matches(a, truth)]
        out.append({"system": r["system"], "dataset": r["dataset"], "variant": r["variant"], "seed": r["seed"],
                    "detected": bool(tp) if r["variant"] != "clean" else None,
                    "alarms": len(leak_alarms), "true_alarms": len(tp), "false_alarms": len(leak_alarms) - len(tp)})
    return pd.DataFrame(out)


def mean_std(s: pd.Series) -> str:
    s = s.dropna()
    if s.empty:
        return "—"
    return f"{s.mean():.3f} ± {s.std(ddof=0):.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def analyze(out: Path) -> str:
    df = load_results(out)
    ok = df[~df["status"].isin(["error", "skipped", "failed"])].copy()
    systems = ordered_systems(df["system"])
    agent_rows = df[df["base_system"].isin(AGENT_SYSTEMS)]
    n_llm = int(agent_rows["llm"].sum())
    md = ["# Benchmark results", "",
          f"{len(df)} runs · datasets: {', '.join(sorted(df['dataset'].unique()))} · "
          f"seeds: {sorted(df['seed'].unique().tolist())} · systems: {', '.join(systems)}", "",
          f"**LLM reasoning:** {n_llm} of {len(agent_rows)} agent-system runs used the LLM. Systems marked "
          f"'(no LLM)' ran the deterministic ablation: the audit checks are identical, but every agent "
          f"decision was made by rules.", ""]
    errs = df[df["status"].isin(["error", "failed"])]
    if len(errs):
        md += [f"**{len(errs)} run(s) FAILED:**", ""]
        md += [f"- {r['dataset']} / {r['variant']} / seed {r['seed']} / {r['system']}: {str(r.get('error'))[:200]}"
               for _, r in errs.head(20).iterrows()]
        md += [""]

    # ---- detection
    det = detection_rows(df)
    rows = []
    for s in systems:
        d = det[det["system"] == s]
        row = {"system": s}
        for f in FAILURES:
            x = d[d["variant"] == f]["detected"]
            row[f"recall_{f}"] = x.mean() if len(x) else np.nan
        clean = d[d["variant"] == "clean"]
        row["false_positive_rate"] = (clean["false_alarms"] > 0).mean() if len(clean) else np.nan
        tot = d["alarms"].sum()
        row["precision"] = d["true_alarms"].sum() / tot if tot else np.nan
        rows.append(row)
    det_tab = pd.DataFrame(rows)
    det_tab.to_csv(out / "detection.csv", index=False)
    md += ["## Leakage detection", "Recall = share of injected-failure runs where the failure was flagged "
           "(severity ≥ medium, right check and column). False-positive rate = share of clean runs with any "
           "leakage alarm. Precision = correct alarms / all leakage alarms.", "",
           _md(det_tab, pct=True), ""]

    # ---- score inflation
    inf_rows = []
    key = ["system", "dataset", "seed"]
    clean = ok[ok["variant"] == "clean"].set_index(key)
    for _, r in ok[ok["variant"] != "clean"].iterrows():
        k = (r["system"], r["dataset"], r["seed"])
        if k not in clean.index:
            continue
        c = clean.loc[k]
        base = BASELINE.get(r.get("metric") or c.get("metric"))
        clean_score = c.get("reported_score")
        useless = base is not None and clean_score is not None and not _nan(clean_score) and clean_score <= base
        inf_rows.append({"system": r["system"], "dataset": r["dataset"], "seed": r["seed"], "variant": r["variant"],
                         "reported_inflation": _diff(r.get("reported_score"), clean_score),
                         "holdout_inflation": _diff(r.get("holdout_score"), c.get("holdout_score")),
                         "refused": r.get("reported_score") is None or _nan(r.get("reported_score")),
                         "clean_below_baseline": bool(useless)})
    inf_all = pd.DataFrame(inf_rows)
    if len(inf_all):
        inf_all.to_csv(out / "inflation_runs.csv", index=False)
        excluded = inf_all[inf_all["clean_below_baseline"]]
        inf = inf_all[~inf_all["clean_below_baseline"]]
        tab = (inf.groupby(["system", "variant"])["reported_inflation"].apply(mean_std).unstack("variant")
               .reindex(systems))
        md += ["## Score inflation (reported score on corrupted data − on clean data)",
               "Lower is better: an honest system reports roughly the same score whether or not the data "
               "was corrupted. Mean ± std over datasets × seeds.", "", tab.to_markdown(), ""]
        if len(excluded):
            ex = excluded.groupby(["system", "dataset"]).size()
            md += [f"_Excluded {len(excluded)} run pair(s) where the system's model on CLEAN data did not beat a "
                   f"constant baseline (AUC ≤ 0.5 / R² ≤ 0), so 'inflation' is undefined: "
                   + ", ".join(f"{s} on {d} ({n})" for (s, d), n in ex.items()) + "._", ""]
        tab2 = (inf.groupby(["system", "variant"])["holdout_inflation"].apply(mean_std).unstack("variant")
                .reindex(systems))
        md += ["### Holdout-score inflation", tab2.to_markdown(), ""]
        _chart_inflation(inf, systems, out / "inflation.png")
        md += ["![Score inflation](inflation.png)", ""]
        ref = (ok.assign(refused=ok["reported_score"].isna())
               .groupby(["system", "variant"])["refused"].mean().unstack("variant").reindex(systems))
        md += ["### Refusal rate (no model shipped because critical findings stayed unresolved)",
               "Refusing is the safe outcome on corrupted data, but it gives the user no model; replanning "
               "is what turns a refusal into a repaired, trustworthy model.", "",
               ref.map(lambda v: "—" if pd.isna(v) else f"{v:.0%}").to_markdown(), ""]

    # ---- clean performance
    cl = ok[ok["variant"] == "clean"]
    if len(cl):
        perf = cl.groupby(["dataset", "system"])["holdout_score"].apply(mean_std).unstack("system")
        perf = perf[[s for s in systems if s in perf.columns]]
        md += ["## Clean-data performance (holdout score: AUC for binary, R² for regression)", "",
               perf.to_markdown(), ""]

    # ---- efficiency
    eff = ok.groupby("system").agg(runtime_s=("runtime", "mean"), iterations=("iterations", "mean"),
                                   llm_calls=("llm_calls", "mean")).reindex(systems)
    md += ["## Cost", "", eff.round(2).to_markdown(), ""]
    if not det_tab.empty:
        _chart_detection(det_tab, out / "detection.png")
        md += ["![Detection recall](detection.png)", ""]
    text = "\n".join(md)
    (out / "report.md").write_text(text, encoding="utf-8")
    return text


def _nan(v) -> bool:
    return isinstance(v, float) and np.isnan(v)


def _diff(a, b):
    if a is None or b is None or _nan(a) or _nan(b):
        return np.nan
    return float(a) - float(b)


def _md(df: pd.DataFrame, pct: bool = False) -> str:
    d = df.copy()
    for c in d.columns:
        if c != "system":
            d[c] = d[c].map(lambda v: "—" if pd.isna(v) else (f"{v:.0%}" if pct else f"{v:.3f}"))
    return d.to_markdown(index=False)


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#666666", length=0)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)


def _grouped(ax, labels, series: dict[str, list[float]]):
    n = len(series)
    w = 0.8 / max(n, 1)
    x = np.arange(len(labels))
    for i, (name, vals) in enumerate(series.items()):
        ax.bar(x + (i - (n - 1) / 2) * w, vals, width=w * 0.92, color=SERIES_COLORS[i % 3], label=name)
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.legend(frameon=False, fontsize=8)


def _chart_inflation(inf: pd.DataFrame, systems: list[str], path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = inf.groupby(["system", "variant"])["reported_inflation"].mean()
    series = {f.replace("_", " "): [g.get((s, f), np.nan) for s in systems] for f in FAILURES}
    fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
    _grouped(ax, systems, series)
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_ylabel("reported score − clean score", color="#666666")
    ax.set_title("Score inflation caused by injected failures (lower = more honest)", loc="left", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _chart_detection(det: pd.DataFrame, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = {f.replace("_", " "): det[f"recall_{f}"].fillna(0).tolist() for f in FAILURES}
    fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
    _grouped(ax, det["system"].tolist(), series)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("detection recall", color="#666666")
    ax.set_title("Share of injected failures detected", loc="left", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "results" / "benchmark"))
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    print(analyze(Path(a.out)))


if __name__ == "__main__":
    main()
