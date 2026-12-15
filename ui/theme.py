"""UI helpers: labels, status badges, formatting and charts.

All styling comes from .streamlit/config.toml (light + dark). Only native Streamlit elements
are used, so everything follows the theme. Status is always shown as colour + icon + text,
never colour alone.
"""
from __future__ import annotations

import math
import re

import altair as alt
import pandas as pd
import streamlit as st

AGENTS = [
    ("orchestrator", "Orchestrator"),
    ("profiler", "Data Profiler"),
    ("feature_engineering", "Feature Engineering"),
    ("model_selector", "Model Selector"),
    ("training", "Training & Tuning"),
    ("auditor", "Methodology Auditor"),
    ("report", "Report Writer"),
]
AGENT_NAME = dict(AGENTS) | {"router": "Orchestrator", "human_gate": "Human approval"}

RUN_STATUS = {  # label, badge colour, icon
    "queued": ("Queued", "gray", ":material/schedule:"),
    "running": ("Running", "blue", ":material/autorenew:"),
    "awaiting_approval": ("Waiting for approval", "orange", ":material/front_hand:"),
    "finished": ("Finished", "green", ":material/check_circle:"),
    "error": ("Failed", "red", ":material/error:"),
    "cancelled": ("Stopped", "gray", ":material/stop_circle:"),
    "interrupted": ("Interrupted", "gray", ":material/link_off:"),
}

SEVERITY = {
    "critical": ("Critical", "red", ":material/block:"),
    "high": ("High", "orange", ":material/priority_high:"),
    "medium": ("Medium", "yellow", ":material/warning:"),
    "low": ("Low", "gray", ":material/info:"),
}
CHECK_STATE = {
    "pass": ("Pass", "green", ":material/check:"),
    "not_applicable": ("Not applicable", "gray", ":material/remove:"),
    "error": ("Check failed", "red", ":material/error:"),
}
SEV_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
CHECK_ORDER = ["target_leakage", "duplicate_leakage", "preprocessing_leakage", "temporal_leakage",
               "cv_scheme", "distribution_shift", "fitting"]
CHECK_NAME = {
    "target_leakage": "Target leakage",
    "duplicate_leakage": "Duplicate leakage",
    "preprocessing_leakage": "Preprocessing leakage",
    "temporal_leakage": "Temporal leakage",
    "cv_scheme": "Validation scheme",
    "distribution_shift": "Train/test shift",
    "fitting": "Over/under-fitting",
}
METRIC_NAME = {"roc_auc": "ROC AUC", "f1_macro": "Macro F1", "r2": "R²"}
OUTCOME_TONE = {"completed": "green", "completed_warnings": "orange", "unaudited": "gray",
                "below_baseline": "red", "no_trustworthy_model": "red", "override": "red", "stopped": "gray"}

FAILURE_HINT = {
    "LLM": "Check the provider and model on the Settings page and press “Test configured providers”, "
           "then start the run again.",
    "sandbox": "Start Docker Desktop and build the sandbox image (scripts\\build_sandbox.ps1), or switch off "
               "“Verify the generated training script” under Advanced.",
    "experiment tracking": "MLflow could not write to outputs/mlflow.db. Check the disk and file permissions.",
    "Methodology Auditor": "An audit check crashed. The run was stopped so that a broken check is never "
                           "reported as a pass. The message above names the check.",
    "training": "A model could not be trained on this data. The message above contains the library error.",
    "Report Writer": "The final report could not be produced. The message above says which step failed.",
}


def md_escape(text) -> str:
    """Escape Markdown so column names like f_aux_17 are not turned into italics."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-!|~$])", r"\\\1", str(text))


def fmt(v, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def model_label(family: str | None, task: str | None, fallback: str | None = None) -> str:
    if family == "linear":
        return "Ridge regression" if task == "regression" else "Logistic regression"
    return fallback or (family or "—")


def run_badge(status: str) -> None:
    label, color, icon = RUN_STATUS.get(status, (status, "gray", None))
    st.badge(label, color=color, icon=icon)


def finding_state(f: dict) -> tuple[str, str, str]:
    if f.get("status") == "flag" and f["severity"] in SEVERITY:
        return SEVERITY[f["severity"]]
    return CHECK_STATE.get(f.get("status") or ("pass" if f["severity"] == "none" else "error"),
                           CHECK_STATE["pass"])


def finding_badge(f: dict) -> None:
    label, color, icon = finding_state(f)
    st.badge(label, color=color, icon=icon)


def stepper(events: list[dict], current: str | None, status: str, failed_agent: str | None) -> None:
    """The agents in pipeline order as status chips (colour + icon + name), like CI pipeline stages."""
    seen = {e["agent"] for e in events}
    if seen & {"router", "human_gate"}:
        seen.add("orchestrator")
    alias = {"router": "orchestrator", "human_gate": "orchestrator"}
    cur = alias.get(current or "", current)
    failed = alias.get(failed_agent or "", failed_agent)
    with st.container(horizontal=True, gap="small", vertical_alignment="center", wrap=True):
        for i, (key, name) in enumerate(AGENTS):
            if i:
                st.markdown(":gray[:material/chevron_right:]", width="content")
            if status == "error" and key == failed:
                color, icon, tip = "red", ":material/error:", "failed"
            elif status == "running" and key == cur:
                color, icon, tip = "blue", ":material/autorenew:", "running"
            elif status == "awaiting_approval" and key == "orchestrator":
                color, icon, tip = "orange", ":material/front_hand:", "waiting for your approval"
            elif key in seen:
                color, icon, tip = "green", ":material/check:", "done"
            else:
                color, icon, tip = "gray", ":material/radio_button_unchecked:", "not started"
            st.badge(name, color=color, icon=icon, help=f"{name}: {tip}")


# ----------------------------------------------------------------------------- charts (Altair, theme colours)
def _show(chart, height: int) -> None:
    st.altair_chart(chart.properties(height=height), width="stretch")


def grouped_bars(df: pd.DataFrame, x: str, series: str, value: str, order: list[str],
                 value_title: str | None = None, height: int = 280, x_order: list[str] | None = None) -> None:
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X(f"{x}:N", title=None, sort=x_order, axis=alt.Axis(labelAngle=0, labelLimit=180)),
        xOffset=alt.XOffset(f"{series}:N", sort=order),
        y=alt.Y(f"{value}:Q", title=value_title),
        color=alt.Color(f"{series}:N", sort=order, scale=alt.Scale(domain=order),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{series}:N"), alt.Tooltip(f"{value}:Q", format=".4f")],
    )
    _show(chart, height)


def lines(df: pd.DataFrame, x: str, series: str, value: str, order: list[str],
          x_title: str, value_title: str | None = None, height: int = 260) -> None:
    chart = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2).encode(
        x=alt.X(f"{x}:O", title=x_title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{value}:Q", title=value_title, scale=alt.Scale(zero=False)),
        color=alt.Color(f"{series}:N", sort=order, scale=alt.Scale(domain=order),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip(f"{x}:O"), alt.Tooltip(f"{series}:N"), alt.Tooltip(f"{value}:Q", format=".4f")],
    )
    _show(chart, height)


def hbars(df: pd.DataFrame, label: str, value: str, value_title: str, fmt_: str = ".4f") -> None:
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y(f"{label}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(f"{value}:Q", title=value_title),
        tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=fmt_)],
    )
    _show(chart, 26 * len(df) + 40)


def pred_vs_actual(actual: list[float], pred: list[float]) -> None:
    df = pd.DataFrame({"actual": actual, "predicted": pred})
    lo, hi = float(min(df.min())), float(max(df.max()))
    points = alt.Chart(df).mark_circle(size=28, opacity=0.45).encode(
        x=alt.X("actual:Q", title="Actual"), y=alt.Y("predicted:Q", title="Predicted"),
        tooltip=[alt.Tooltip("actual:Q", format=".3f"), alt.Tooltip("predicted:Q", format=".3f")])
    diag = alt.Chart(pd.DataFrame({"v": [lo, hi]})).mark_line(strokeDash=[4, 4], opacity=0.6, color="gray") \
        .encode(x="v:Q", y="v:Q")
    _show(points + diag, 320)
