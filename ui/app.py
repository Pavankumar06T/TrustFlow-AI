"""TrustML web UI.

    streamlit run ui/app.py        (backend: uvicorn api.main:app --port 8000)
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import api_client as api  # noqa: E402
import theme as ui  # noqa: E402

st.set_page_config(page_title="TrustML", page_icon=":material/verified_user:", layout="wide")

SAMPLES_DIR = ROOT / "samples"
SAMPLES = {  # file: (dataset, what is special about it, target)
    "credit_target_leak.csv": ("German credit", "planted target leak", "class"),
    "adult_duplicates.csv": ("Adult income", "30% duplicated rows", "class"),
    "bank_presplit_encoding.csv": ("Bank marketing", "target encoding computed before the split", "Class"),
    "parkinsons_repeated_patients.csv": ("Parkinson's telemonitoring", "repeated patients", "total_UPDRS"),
    "electricity_time_ordered.csv": ("Electricity prices", "time-ordered rows", "class"),
    "credit_clean.csv": ("German credit", "clean", "class"),
    "california_clean.csv": ("California housing", "clean", "MedHouseVal"),
    "california_target_leak.csv": ("California housing", "planted target leak", "MedHouseVal"),
}


# ----------------------------------------------------------------------------- shared
@st.cache_data(ttl=10, show_spinner=False)
def health() -> dict:
    try:
        return api.health()
    except api.ApiError as exc:
        return {"error": str(exc)}


@st.cache_data(show_spinner=False)
def artifact(run_id: str, name: str) -> bytes | None:
    try:
        return api.artifact(run_id, name)
    except api.ApiError:
        return None


def sidebar() -> None:
    h = health()
    with st.sidebar:
        st.markdown("**System**")
        if "error" in h:
            st.markdown(":red[:material/cloud_off:] Backend unreachable")
            st.caption(h["error"])
            return
        llm = h["llm"]
        if llm["available"]:
            models = ", ".join(f"{p} · {m}" for p, m in llm["models"].items())
            st.markdown(f":green[:material/check_circle:] LLM  \n:gray[{models}]")
        else:
            st.markdown(":red[:material/error:] LLM  \n:gray[No API key, runs cannot start]")
        if h["sandbox"] == "docker":
            st.markdown(":green[:material/check_circle:] Sandbox  \n:gray[Docker]")
        else:
            st.markdown(f":red[:material/error:] Sandbox  \n:gray[{h['sandbox']}]")
        st.markdown((":green[:material/check_circle:] Tracking  \n:gray[MLflow]" if h["mlflow"]
                     else ":gray[:material/remove:] Tracking  \n:gray[Off]"))
        st.caption("Failures stop the run (no fallbacks).")
        st.caption(f"TrustML {h['version']}")


# ----------------------------------------------------------------------------- new run
def page_new() -> None:
    st.title("New run", anchor=False)
    st.caption("Choose a dataset and its target column. The agents profile the data, train and tune models, "
               "audit the methodology for leakage, and correct what the audit finds.")
    h = health()
    left, right = st.columns([3, 2], gap="large")
    df = None
    with left:
        source = st.segmented_control("Data source", ["Upload a CSV", "Sample dataset"], default="Upload a CSV",
                                      key="source")
        if source == "Sample dataset":
            name = st.selectbox("Sample dataset", list(SAMPLES),
                                format_func=lambda f: f"{SAMPLES[f][0]} · {SAMPLES[f][1]}")
            st.caption("Real public datasets. The “planted” ones contain one deliberate problem, so you can see "
                       "the Auditor catch it.")
            if st.button("Use this dataset", icon=":material/table_view:"):
                st.session_state.update(data_bytes=(SAMPLES_DIR / name).read_bytes(), data_name=name,
                                        data_target=SAMPLES[name][2])
        else:
            up = st.file_uploader("CSV file", type=["csv"])
            if up is not None and st.session_state.get("data_name") != up.name:
                st.session_state.update(data_bytes=up.getvalue(), data_name=up.name, data_target=None)
        data = st.session_state.get("data_bytes")
        if not data:
            st.info("No dataset selected yet. Upload a CSV or pick a sample dataset.", icon=":material/upload_file:")
        else:
            try:
                df = pd.read_csv(io.BytesIO(data), low_memory=False)
            except Exception as exc:  # noqa: BLE001
                st.error(f"This file could not be read as CSV: {exc}", icon=":material/error:")
                return
            st.markdown(f"**{ui.md_escape(st.session_state['data_name'])}** · {len(df):,} rows · "
                        f"{df.shape[1]} columns")
            st.dataframe(df.head(100), height=320, width="stretch")

    with right:
        if df is None:
            st.caption("The run settings appear once a dataset is selected.")
            return
        cols = list(df.columns)
        guess = st.session_state.get("data_target")
        if guess not in cols:
            guess = next((c for c in cols if c.lower() in ("target", "label", "class", "y", "outcome")), cols[-1])
        from trustml.ml.profiling import detect_task

        with st.container(border=True):
            target = st.selectbox("Target column", cols, index=cols.index(guess))
            task = detect_task(df[target].dropna())
            metric = {"binary": "ROC AUC", "multiclass": "macro F1", "regression": "R²"}[task]
            st.caption(f"Detected task: {task}. Models are compared on {metric}.")
            c1, c2 = st.columns(2)
            n_trials = c1.number_input("Optuna trials per model", 0, 100, 12)
            max_rows = c2.number_input("Row cap", 1000, 500000, 20000, step=1000)
            lam = c1.number_input("Audit penalty λ", 0.0, 5.0, 1.0, 0.1,
                                  help="Trust-adjusted score = CV score − λ × sum of finding weights.")
            max_it = c2.number_input("Max audit iterations", 1, 8, 4)
            hitl = st.segmented_control(
                "Human approval", ["interactive", "auto"], default="interactive", required=True,
                format_func={"interactive": "Ask me", "auto": "Automatic policy"}.get,
                help="Ask before dropping many rows or shipping a model with unresolved critical findings.")
            with st.expander("Advanced"):
                use_auditor = st.toggle("Methodology Auditor", value=True, help="Switch off only for ablation studies.")
                use_replan = st.toggle("Audit-driven replanning", value=True)
                explain = st.toggle("SHAP explanations", value=True)
                verify = st.toggle("Verify the generated training script in the Docker sandbox", value=True)
                tune_timeout = st.number_input("Tuning time limit per model (seconds)", 10, 900, 60, step=10)

        problems = [h["error"]] if "error" in h else \
            [p for p in (h.get("llm_problem"), h.get("sandbox_problem") if verify else None) if p]
        if problems:
            st.error("This run cannot start:\n\n" + "\n".join(f"- {ui.md_escape(p)}" for p in problems),
                     icon=":material/block:")
        if st.button("Start run", type="primary", icon=":material/play_arrow:", disabled=bool(problems),
                     width="stretch"):
            cfg = {"lam": lam, "max_iterations": int(max_it), "n_trials": int(n_trials), "max_rows": int(max_rows),
                   "hitl": hitl, "use_llm": True, "use_auditor": use_auditor, "use_replanning": use_replan,
                   "explain": explain, "verify_code": verify, "tune_timeout": int(tune_timeout)}
            try:
                st.session_state["run_id"] = api.start_run(st.session_state["data_name"], data, target, cfg)
                st.switch_page(PAGES["run"])
            except api.ApiError as exc:
                st.error(str(exc), icon=":material/error:")


# ----------------------------------------------------------------------------- run monitor
def page_run() -> None:
    rid = st.session_state.get("run_id")
    if not rid:
        try:
            runs = api.list_runs()
        except api.ApiError as exc:
            st.error(str(exc), icon=":material/cloud_off:")
            return
        if not runs:
            st.title("Run monitor", anchor=False)
            st.info("No runs yet. Start one from New run.", icon=":material/info:")
            return
        rid = runs[0]["run_id"]
        st.session_state["run_id"] = rid
    try:
        snap = api.get_run(rid)
    except api.ApiError as exc:
        st.error(str(exc), icon=":material/error:")
        return
    live = snap["status"] in ("running", "queued")

    @st.fragment(run_every=2.0 if live else None)
    def body():
        s = api.get_run(rid)
        if live and s["status"] not in ("running", "queued"):
            st.rerun()
        render_run(s)

    body()


def _llm_summary(s: dict) -> str:
    if not s["config"].get("use_llm", True):
        return "LLM disabled for this run"
    u = s.get("llm_usage") or {}
    parts = [f"{u.get('calls', 0)} LLM calls"]
    for key, word in (("cached", "cached"), ("retries", "retries"), ("failovers", "failovers")):
        if u.get(key):
            parts.append(f"{u[key]} {word}")
    return ", ".join(parts)


def render_run(s: dict) -> None:
    stt = s["state"] or {}
    final = stt.get("final") or {}
    meta, cfg, events = s["meta"], s["config"], s["events"]
    task = stt.get("task")

    head, action = st.columns([6, 1], vertical_alignment="bottom")
    with head:
        st.title(ui.md_escape(meta.get("dataset") or "Run"), anchor=False)
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            ui.run_badge(s["status"])
            st.caption(f"Target `{meta.get('target')}` · {task or 'detecting task'} · run `{s['run_id']}` · "
                       f"{s['elapsed']:.0f} s · {_llm_summary(s)}")
    with action:
        if s["status"] in ("running", "queued", "awaiting_approval"):
            stopping = any(e["action"] == "Stop requested" for e in events)
            if st.button("Stopping…" if stopping else "Stop run", icon=":material/stop:", disabled=stopping,
                         width="stretch", help="The agents stop at the next safe point."):
                try:
                    api.cancel_run(s["run_id"])
                    st.rerun()
                except api.ApiError as exc:
                    st.error(str(exc))

    error_agent = (s.get("error_info") or {}).get("agent")
    ui.stepper(events, s.get("current_agent"), s["status"], error_agent)
    replans = sum(e["action"].startswith("Decision: replan") for e in events)
    st.caption(f"Audit iteration {(stt.get('iteration') or 0) + 1} of {cfg['max_iterations']} · "
               f"{replans} correction(s) applied")

    if s["status"] == "error":
        info = s.get("error_info") or {}
        comp = info.get("component")
        where = ui.AGENT_NAME.get(error_agent or "", "the pipeline")
        st.error(f"**Run failed in {where}**" + (f" ({comp})" if comp else "") + "\n\n"
                 + ui.md_escape(info.get("message") or s.get("error") or "")
                 + (f"\n\n{ui.FAILURE_HINT[comp]}" if comp in ui.FAILURE_HINT else ""), icon=":material/error:")
    elif s["status"] == "cancelled":
        st.info("This run was stopped before it finished, so there is no model or report.", icon=":material/stop_circle:")
    elif s["status"] == "awaiting_approval" and s.get("pending_approval"):
        _approval(s)
    elif s["status"] == "finished" and final.get("status") in ("below_baseline", "no_trustworthy_model",
                                                                "override", "stopped"):
        st.warning(final.get("status_text", ""), icon=":material/warning:")

    findings = stt.get("findings") or []
    lb = stt.get("leaderboard") or []
    best = stt.get("best_model")
    brow = next((r for r in lb if r["model"] == best), None)
    metric = ui.METRIC_NAME.get(stt.get("metric"), stt.get("metric") or "score")
    n_crit = sum(f["severity"] == "critical" for f in findings)
    n_warn = sum(f["severity"] in ("high", "medium") for f in findings)
    with st.container(border=True):
        c = st.columns([1.7, 1, 1.15, 1.05, 1])
        c[0].metric("Selected model", ui.model_label(best, task, final.get("model_label") or (brow or {}).get("label")))
        c[1].metric(f"CV {metric}", ui.fmt(final.get("cv_score") if final else (brow or {}).get("cv_mean")))
        c[2].metric("Trust-adjusted score", ui.fmt(final.get("tas") if final else (brow or {}).get("tas")),
                    help=f"CV score minus λ ({cfg['lam']}) × the weights of the audit findings.")
        c[3].metric(f"Holdout {metric}", ui.fmt(final.get("holdout_score")))
        c[4].metric("Critical / other", f"{n_crit} / {n_warn}",
                    help="Open audit findings. Critical findings reject a model; other (medium or high) findings "
                         "lower its trust-adjusted score.")

    tabs = st.tabs(["Audit", "Models", "Iterations", "Data", "Explanations", "Report", "Log"])
    with tabs[0]:
        tab_audit(stt, events)
    with tabs[1]:
        tab_models(stt)
    with tabs[2]:
        tab_iterations(stt, events)
    with tabs[3]:
        tab_data(stt)
    with tabs[4]:
        tab_explanations(stt, final)
    with tabs[5]:
        tab_report(s, final)
    with tabs[6]:
        tab_log(events)


def _approval(s: dict) -> None:
    req = s["pending_approval"]
    with st.container(border=True):
        st.markdown(":orange[:material/front_hand:] **Approval needed**")
        st.markdown(ui.md_escape(req.get("question", "")))
        if req.get("reason"):
            st.caption(req["reason"])
        for cf in req.get("critical_findings") or []:
            st.markdown(f"- {ui.md_escape(cf)}")
        override = req.get("kind") == "override"
        with st.container(horizontal=True, gap="small"):
            if st.button("Ship the flagged model" if override else "Approve", type="primary"):
                api.approve(s["run_id"], True)
                st.rerun()
            if st.button("Stop without a model" if override else "Reject"):
                api.approve(s["run_id"], False)
                st.rerun()


def tab_audit(stt: dict, events: list[dict]) -> None:
    findings = stt.get("findings") or []
    diag = stt.get("diagnosis") or {}
    if diag.get("source") == "disabled":
        st.info("The Methodology Auditor was switched off for this run (ablation).", icon=":material/info:")
        return
    if not findings:
        st.caption("The Auditor reports after the first round of training.")
        return

    fixes = [e for e in events if e["action"].startswith("Decision: replan") or e["agent"] == "human_gate"]
    if fixes:
        st.subheader("Corrections applied", anchor=False)
        for e in fixes:
            label = e["action"].replace("Decision: ", "").replace("_", " ")
            st.markdown(f"- **{ui.md_escape(label[0].upper() + label[1:])}**: {ui.md_escape(e['reason'])}")

    st.subheader(f"Checks in the final audit (iteration {(stt.get('iteration') or 0) + 1})", anchor=False)
    by_check: dict[str, list[dict]] = {}
    for f in findings:
        by_check.setdefault(f["check"], []).append(f)
    with st.container(border=True):
        for check in [c for c in ui.CHECK_ORDER if c in by_check]:
            fs = by_check[check]
            worst = max(fs, key=lambda f: (ui.SEV_RANK.get(f["severity"], 0), f.get("status") == "error"))
            c1, c2, c3, c4 = st.columns([2, 1.5, 7, 1.2], vertical_alignment="center")
            c1.markdown(f"**{ui.CHECK_NAME.get(check, check)}**")
            with c2:
                ui.finding_badge(worst)
            extra = f" (+{len(fs) - 1} more)" if len(fs) > 1 else ""
            c3.markdown(ui.md_escape(worst["message"]) + extra)
            with c4.popover("Evidence", width="stretch"):
                for f in fs:
                    st.markdown(f"**{f['id']}** · {ui.finding_state(f)[0]}"
                                + (f" · model {f['model']}" if f.get("model") else ""))
                    if f.get("route") and f.get("action"):
                        st.caption(f"Routed to {ui.AGENT_NAME.get(f['route'], f['route'])}: {f['action']['type']}")
                    st.json(f["evidence"], expanded=False)

    st.subheader("Diagnosis", anchor=False)
    source = {"llm": "Written by the LLM from the evidence above, checked by guardrails.",
              "rules": "Rule-based summary (LLM disabled for this run).",
              "nothing flagged": "Nothing was flagged, so no LLM interpretation was needed."}.get(diag.get("source"), "")
    st.markdown(ui.md_escape(diag.get("summary", "")))
    if source:
        st.caption(source)
    if diag.get("critique"):
        with st.expander("Self-critique"):
            for c in diag["critique"]:
                st.markdown(f"- {ui.md_escape(c)}")

    trail = stt.get("audit_log") or []
    if len(trail) > 1:
        st.subheader("Audit history", anchor=False)
        rows = []
        for it in trail:
            row = {"Iteration": it["iteration"] + 1, "Best trusted model": it.get("best_model") or "none (all rejected)"}
            for f in it["findings"]:
                name = ui.CHECK_NAME.get(f["check"], f["check"])
                prev = row.get(name)
                if prev is None or ui.SEV_RANK.get(f["severity"], 0) > ui.SEV_RANK.get(prev.lower(), 0):
                    row[name] = f["severity"].capitalize() if f["severity"] != "none" else \
                        {"not_applicable": "N/A", "error": "Failed"}.get(f.get("status"), "Pass")
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def tab_models(stt: dict) -> None:
    lb = stt.get("leaderboard") or []
    if not lb:
        st.caption("Models appear here after training.")
        return
    task = stt.get("task")
    rows = [{"Rank": r["rank"], "Model": ui.model_label(r["model"], task, r["label"]), "CV": r["cv_mean"],
             "± std": r["cv_std"], "Train": r["train_mean"], "Penalty": r["penalty"], "Trust-adjusted": r["tas"],
             "Status": ("Rejected by " + ", ".join(r["rejected_by"])) if r["rejected"] else "Accepted"} for r in lb]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4f")
                                for c in ("CV", "± std", "Train", "Penalty", "Trust-adjusted")})
    long = []
    for r in lb:
        name = ui.model_label(r["model"], task, r["label"]) + (" (rejected)" if r["rejected"] else "")
        long += [{"Model": name, "Score": "CV score", "Value": r["cv_mean"]},
                 {"Model": name, "Score": "Trust-adjusted score", "Value": r["tas"]}]
    st.caption("CV score and trust-adjusted score per model")
    ui.grouped_bars(pd.DataFrame(long).dropna(), "Model", "Score", "Value", ["CV score", "Trust-adjusted score"])
    res = stt.get("results") or []
    if res:
        with st.expander("Tuned hyperparameters"):
            for r in res:
                st.markdown(f"**{ui.model_label(r['model'], task, r['label'])}** · {r['n_trials']} trials · "
                            f"{r['seconds']} s")
                st.json(r["params"], expanded=False)


def tab_iterations(stt: dict, events: list[dict]) -> None:
    hist = stt.get("history") or []
    if not hist:
        st.caption("The first audit has not finished yet.")
        return
    long = []
    for h in hist:
        long.append({"Iteration": h["iteration"] + 1, "Series": "Highest CV (any model)",
                     "Value": h.get("top_cv", h["best_cv"])})
        long.append({"Iteration": h["iteration"] + 1, "Series": "Best trusted score", "Value": h["best_tas"]})
    st.caption("Highest raw CV score vs best trusted score per audit iteration. A missing trusted point means every "
               "model was rejected in that iteration.")
    ui.lines(pd.DataFrame(long).dropna(), "Iteration", "Series", "Value",
             ["Highest CV (any model)", "Best trusted score"], "Audit iteration")
    rows = []
    for h in hist:
        sc, p = h["severity_counts"], h["plan"]
        split = p.get("split") or ""
        if split in ("group", "time"):
            split += f" ({p.get('group_col') or p.get('time_col')})"
        best_name = ui.model_label(h["best_model"], stt.get("task"),
                                   next((r["label"] for r in stt.get("leaderboard") or [] if r["model"] == h["best_model"]),
                                        h["best_model"])) if h["best_model"] else "none (all rejected)"
        rows.append({"Iteration": h["iteration"] + 1, "Best trusted model": best_name,
                     "Top CV": h.get("top_cv"), "Trusted CV": h["best_cv"], "Trust-adjusted": h["best_tas"],
                     "Critical": sc["critical"], "High": sc["high"], "Medium": sc["medium"], "Split": split,
                     "Dropped columns": ", ".join(p.get("drop_columns") or []), "Deduplicated": bool(p.get("dedupe"))})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4f")
                                for c in ("Top CV", "Trusted CV", "Trust-adjusted")})
    decisions = [e for e in events if e["action"].startswith("Decision") or e["agent"] == "human_gate"
                 or e["action"] in ("LLM reasoning", "Human approval required")]
    if decisions:
        st.subheader("Orchestrator decisions", anchor=False)
        for e in decisions:
            tag = " · LLM" if e.get("llm") else ""
            st.markdown(f"- **{ui.md_escape(e['action'])}**{tag}: {ui.md_escape(e['reason'])}")


def tab_data(stt: dict) -> None:
    p = stt.get("profile")
    if not p:
        st.caption("Profiling…")
        return
    with st.container(border=True):
        c = st.columns(5)
        c[0].metric("Rows", f"{p['n_rows']:,}")
        c[1].metric("Columns", p["n_cols"])
        c[2].metric("Task", p["task"])
        c[3].metric("Duplicate rows", f"{p['duplicate_frac']:.1%}")
        c[4].metric("Missing cells", f"{p['missing_cells_frac']:.1%}")
    for w in p.get("warnings", []):
        st.markdown(f":orange[:material/warning:] {ui.md_escape(w)}")
    notes = p.get("llm_notes")
    if notes:
        st.subheader("LLM review of column names", anchor=False)
        st.markdown(ui.md_escape(notes.get("notes") or "No column looks suspicious by name."))
        for s in notes.get("suspicious_columns", []):
            st.markdown(f"- `{s['column']}`: {ui.md_escape(s.get('reason', ''))}")
    spec = stt.get("feature_spec") or {}
    dropped = spec.get("dropped", {})
    st.subheader("Columns", anchor=False)
    rows = [{"Column": c["name"], "Role": c["role"].replace("_", " "), "Type": c["dtype"], "Unique": c["n_unique"],
             "Missing": c["missing"], "Used": ("No: " + dropped[c["name"]]) if c["name"] in dropped else "Yes"}
            for c in p["columns"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=360,
                 column_config={"Missing": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    if p.get("class_balance"):
        st.caption("Class balance")
        ui.hbars(pd.DataFrame({"Class": list(p["class_balance"]), "Share": list(p["class_balance"].values())}),
                 "Class", "Share", "Share of rows", ".1%")


def tab_explanations(stt: dict, final: dict) -> None:
    if not final:
        st.caption("Available when the Report Writer has finished.")
        return
    shap, hold = final.get("shap"), final.get("holdout") or {}
    left, right = st.columns([3, 2], gap="large")
    with left:
        if shap and shap.get("columns"):
            st.caption("Most influential columns (mean absolute SHAP value)")
            items = list(shap["columns"].items())[:15]
            ui.hbars(pd.DataFrame({"Column": [k for k, _ in items], "Importance": [v for _, v in items]}),
                     "Column", "Importance", "Mean |SHAP|")
        elif final.get("model_label"):
            st.caption("SHAP explanations were switched off for this run.")
        pi = final.get("permutation_importance")
        if pi:
            st.caption("Permutation importance on the holdout set")
            st.dataframe(pd.DataFrame([{"Column": k, "Importance": v["mean"], "± std": v["std"]} for k, v in pi.items()]),
                         hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ("Importance", "± std")})
    with right:
        if "confusion_matrix" in hold:
            cm, names = hold["confusion_matrix"], final.get("classes") or []
            lab = [str(names[i]) if isinstance(i, int) and i < len(names) else str(i) for i in cm["labels"]]
            st.caption("Confusion matrix on the holdout set (rows: actual, columns: predicted)")
            st.dataframe(pd.DataFrame(cm["matrix"], index=lab, columns=lab), width="stretch")
        elif "pred_vs_actual" in hold:
            st.caption("Predicted vs actual on the holdout set")
            ui.pred_vs_actual(hold["pred_vs_actual"]["y"], hold["pred_vs_actual"]["pred"])
        metrics = {k: v for k, v in hold.items() if isinstance(v, float)}
        if metrics:
            st.dataframe(pd.DataFrame([{"Holdout metric": k.replace("_", " "), "Value": v} for k, v in metrics.items()]),
                         hide_index=True, width="stretch",
                         column_config={"Value": st.column_config.NumberColumn(format="%.4f")})


def tab_report(s: dict, final: dict) -> None:
    if s["status"] != "finished" or not final:
        st.caption("The report is written when the run finishes.")
        return
    rid = s["run_id"]
    st.subheader("Summary", anchor=False)
    st.markdown(ui.md_escape(final.get("executive_summary", "")))
    rep = final.get("reproducibility") or {}
    if rep.get("status") == "verified":
        st.success(f"Reproducibility verified in the {rep['backend']} sandbox: the generated script re-trained the "
                   f"model and scored {ui.fmt(rep.get('script_score'))} (run: {ui.fmt(rep.get('run_score'))}).",
                   icon=":material/verified:")
    elif rep.get("status") == "not run":
        st.caption("The generated training script was not re-run in the sandbox (switched off for this run).")
    names = [("model_card.md", "Model card"), ("audit_report.md", "Audit report"), ("train_pipeline.py", "Training script"),
             ("model.joblib", "Trained model"), ("decision_log.json", "Decision log"), ("leaderboard.csv", "Leaderboard")]
    with st.container(horizontal=True, gap="small"):
        for name, label in names:
            data = artifact(rid, name)
            if data:
                st.download_button(label, data, file_name=name, icon=":material/download:")
    t1, t2, t3 = st.tabs(["Model card", "Audit report", "Training script"])
    with t1:
        md = artifact(rid, "model_card.md")
        st.markdown(md.decode() if md else "Not available.")
    with t2:
        md = artifact(rid, "audit_report.md")
        st.markdown(md.decode() if md else "Not available.")
    with t3:
        code = artifact(rid, "train_pipeline.py")
        st.code(code.decode() if code else "", language="python")


def tab_log(events: list[dict]) -> None:
    if not events:
        st.caption("Waiting for the first agent.")
        return
    view = st.segmented_control("Show", ["All events", "Warnings and errors", "LLM decisions"], default="All events",
                                required=True, key="log_view", label_visibility="collapsed")
    rows = [e for e in events if view == "All events"
            or (view == "Warnings and errors" and e.get("level") in ("warning", "error"))
            or (view == "LLM decisions" and e.get("llm"))]
    df = pd.DataFrame([{"Time (s)": e["t"], "Agent": ui.AGENT_NAME.get(e["agent"], e["agent"]), "Event": e["action"],
                        "Details": e["reason"], "LLM": bool(e.get("llm")), "Level": e.get("level", "info")}
                       for e in reversed(rows)])
    if df.empty:
        st.caption("Nothing to show for this filter.")
        return
    sel = st.dataframe(df, hide_index=True, width="stretch", height=420, on_select="rerun",
                       selection_mode="single-row", key="log_table",
                       column_config={"Time (s)": st.column_config.NumberColumn(format="%.1f", width="small"),
                                      "Details": st.column_config.TextColumn(width="large"),
                                      "LLM": st.column_config.CheckboxColumn(width="small")})
    picked = sel.selection.rows if sel and sel.selection else []
    if picked:
        e = list(reversed(rows))[picked[0]]
        with st.container(border=True):
            st.markdown(f"**{ui.md_escape(e['action'])}** · {ui.AGENT_NAME.get(e['agent'], e['agent'])} · {e['t']:.1f} s")
            st.markdown(ui.md_escape(e["reason"]))
            if e.get("evidence"):
                st.json(e["evidence"], expanded=False)
    else:
        st.caption("Select a row to see its full details and evidence.")


# ----------------------------------------------------------------------------- history
def page_history() -> None:
    st.title("History", anchor=False)
    try:
        runs = api.list_runs()
    except api.ApiError as exc:
        st.error(str(exc), icon=":material/cloud_off:")
        return
    if not runs:
        st.info("No runs yet. Start one from New run.", icon=":material/info:")
        return
    df = pd.DataFrame([{"Started (UTC)": (r.get("created") or "").replace("T", " ")[:16], "Dataset": r.get("dataset"),
                        "Target": r.get("target"), "Task": r.get("task"),
                        "Status": ui.RUN_STATUS.get(r["status"], (r["status"],))[0],
                        "Outcome": (r.get("outcome") or "").replace("_", " "),
                        "Model": r.get("best_model"), "Trust-adjusted": r.get("tas"), "Run": r["run_id"]} for r in runs])
    ev = st.dataframe(df, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                      column_config={"Trust-adjusted": st.column_config.NumberColumn(format="%.4f")})
    sel = ev.selection.rows if ev and ev.selection else []
    if sel:
        rid = df.iloc[sel[0]]["Run"]
        if st.button(f"Open run {rid}", type="primary", icon=":material/open_in_new:"):
            st.session_state["run_id"] = rid
            st.switch_page(PAGES["run"])
    else:
        st.caption("Select a row to open the run.")


# ----------------------------------------------------------------------------- benchmark
def page_benchmark() -> None:
    st.title("Benchmark", anchor=False)
    st.caption("Seeded-failure benchmark: public datasets with planted problems, compared across systems. "
               "Systems marked “(no LLM)” ran the deterministic ablation.")
    try:
        b = api.benchmark()
    except api.ApiError as exc:
        st.error(str(exc), icon=":material/cloud_off:")
        return
    if not b.get("available"):
        st.info("No benchmark results yet.", icon=":material/info:")
        st.code("python -m benchmark.run --no-llm --quick     # smoke test, about 10 minutes\n"
                "python -m benchmark.run --no-llm --workers 4  # full: 6 datasets x 4 variants x 3 seeds\n"
                "python -m benchmark.analyze", language="bash")
        return
    det = pd.DataFrame(b.get("detection") or [])
    if len(det):
        st.subheader("Leakage detection", anchor=False)
        st.caption("Recall: share of runs where the planted problem was flagged. False-positive rate: share of clean "
                   "runs with a leakage alarm.")
        det = det.rename(columns={"system": "System", "recall_target_leakage": "Recall: target leakage",
                                  "recall_duplicates": "Recall: duplicates",
                                  "recall_preprocessing_leakage": "Recall: pre-split encoding",
                                  "false_positive_rate": "False-positive rate", "precision": "Precision"})
        st.dataframe(det, hide_index=True, width="stretch",
                     column_config={c: st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)
                                    for c in det.columns if c != "System"})
    inf = pd.DataFrame(b.get("inflation_runs") or [])
    if len(inf):
        if "clean_below_baseline" in inf:
            inf = inf[~inf["clean_below_baseline"].astype(bool)]
        st.subheader("Score inflation", anchor=False)
        st.caption("Reported score on corrupted data minus the score on clean data (lower is more honest). "
                   "A missing bar means the system refused to ship a model. Runs where the clean model does not "
                   "beat a constant baseline are excluded.")
        g = inf.groupby(["system", "variant"], as_index=False)["reported_inflation"].mean()
        g["variant"] = g["variant"].str.replace("_", " ")
        base_order = ["trustml", "trustml_no_replan", "trustml_no_auditor", "linear_pipeline", "single_llm", "flaml",
                      "autogluon"]
        systems = sorted(g["system"].unique(), key=lambda n: (base_order.index(n.split(" (")[0])
                                                              if n.split(" (")[0] in base_order else 99, n))
        ui.grouped_bars(g.rename(columns={"system": "System", "variant": "Problem", "reported_inflation": "Inflation"}),
                        "System", "Problem", "Inflation", ["target leakage", "duplicates", "preprocessing leakage"],
                        "Score inflation", height=320, x_order=systems)
    with st.expander("Full benchmark report"):
        st.markdown(b.get("report_md", ""))
    runs = pd.DataFrame(b.get("runs") or [])
    if len(runs):
        with st.expander(f"All {len(runs)} runs"):
            st.dataframe(runs, hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- settings
PROVIDER_INFO = {
    "gemini": ("Google Gemini", "Main provider", "https://aistudio.google.com/apikey",
               "Recommended: gemini-2.5-flash. Faster: gemini-flash-lite-latest."),
    "groq": ("Groq", "Backup provider", "https://console.groq.com/keys", ""),
    "openrouter": ("OpenRouter", "Backup provider", "https://openrouter.ai/keys", ""),
}


def page_settings() -> None:
    st.title("Settings", anchor=False)
    st.caption("LLM providers used by the agents. Keys go to the local backend only and are shown masked; they are "
               "never written to run logs, reports or snapshots. “Remember” saves them to the git-ignored .env file.")
    try:
        cur = api.llm_settings()
    except api.ApiError as exc:
        st.error(str(exc), icon=":material/error:")
        return
    with st.form("llm_settings", clear_on_submit=True, border=False):
        cols = st.columns(3, gap="medium")
        updates: dict[str, dict] = {}
        for col, (name, info) in zip(cols, cur["providers"].items()):
            title, role, url, tip = PROVIDER_INFO[name]
            with col, st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(f"{role} · [Get a key]({url})")
                if info["configured"]:
                    st.badge(f"Key set {info['key']}", color="green", icon=":material/key:")
                else:
                    st.badge("No key", color="gray", icon=":material/key_off:")
                key = st.text_input("API key", type="password", key=f"k_{name}",
                                    placeholder="Leave empty to keep the current key")
                model = st.text_input("Model", value=info["model"], key=f"m_{name}", help=tip or None)
                remove = st.checkbox("Remove the saved key", key=f"r_{name}", disabled=not info["configured"])
                upd: dict = {}
                if remove:
                    upd["api_key"] = ""
                elif key.strip():
                    upd["api_key"] = key.strip()
                if model.strip() and model.strip() != info["model"]:
                    upd["model"] = model.strip()
                if upd:
                    updates[name] = upd
        order = st.multiselect("Provider order (the first is tried first; the next one is used only if it fails)",
                               list(PROVIDER_INFO), default=cur["order"], format_func=lambda n: PROVIDER_INFO[n][0])
        persist = st.toggle("Remember on this computer (save to .env)", value=True)
        submitted = st.form_submit_button("Save", type="primary")
    if submitted:
        try:
            new_order = order if order and order != cur["order"] else None
            if not updates and new_order is None:
                st.info("Nothing changed.", icon=":material/info:")
            else:
                api.save_llm_settings(updates, new_order, persist)
                health.clear()
                st.toast("Settings saved")
                st.rerun()
        except api.ApiError as exc:
            st.error(str(exc), icon=":material/error:")

    st.subheader("Connection test", anchor=False)
    st.caption("Sends one small JSON request to each configured provider, the same way the agents do.")
    if st.button("Test configured providers", icon=":material/network_check:"):
        with st.spinner("Contacting providers…"):
            try:
                res = api.test_llm()
            except api.ApiError as exc:
                st.error(str(exc), icon=":material/error:")
                res = {}
        for name, r in res.items():
            title = PROVIDER_INFO[name][0]
            if not r["configured"]:
                st.markdown(f":gray[:material/remove:] **{title}**: no key")
            elif r["ok"]:
                st.markdown(f":green[:material/check_circle:] **{title}** · `{r.get('model')}`: {ui.md_escape(r['message'])}")
            else:
                st.markdown(f":red[:material/error:] **{title}** · `{r.get('model')}`: {ui.md_escape(r['message'])}")


PAGES = {
    "new": st.Page(page_new, title="New run", icon=":material/add_circle:", default=True),
    "run": st.Page(page_run, title="Run monitor", icon=":material/monitoring:", url_path="run"),
    "history": st.Page(page_history, title="History", icon=":material/history:", url_path="history"),
    "benchmark": st.Page(page_benchmark, title="Benchmark", icon=":material/bar_chart:", url_path="benchmark"),
    "settings": st.Page(page_settings, title="Settings", icon=":material/settings:", url_path="settings"),
}

nav = st.navigation(list(PAGES.values()))
sidebar()
nav.run()
