# TrustML — Implementation Plan

Leakage-Aware Multi-Agent System for Trustworthy Autonomous ML Pipeline Generation and Auditing.

This document goes from the idea (L0) to the high-level architecture (L1) to the
mid-level design of every module (L2). Code lives in `trustml/`, `api/`, `ui/`, `benchmark/`.

---

## L0 — The idea

Data-science agents are scored on final accuracy. Leakage *raises* accuracy, so an
accuracy-only agent is rewarded for cheating. TrustML is a multi-agent AutoML system that
**audits its own methodology**, **repairs** what it finds by routing the fix to the
responsible agent, and **ranks models by a Trust-Adjusted Score (TAS)** so that a leaky
model can never win.

```
TAS(model) = CV_metric(model) − λ · Σ severity_weight(findings)
critical finding  ⇒  model rejected regardless of metric
```

Scope (reduced plan):

| Item | Decision |
|---|---|
| Core | Orchestrator + 6 agents, Methodology Auditor, replanning, TAS |
| LLM | API only: Gemini Flash (main) → Groq → OpenRouter (provider failover). A key is required; no rule-based fallback. |
| Datasets | 5–6 public tabular, incl. one time-ordered and one grouped |
| Seeds | 3 |
| Systems compared | single-LLM agent, linear multi-agent pipeline, FLAML, AutoGluon (optional), TrustML |
| Ablations | no Auditor, no replanning |
| Injected failures | target leakage, duplicate rows, preprocessing leakage |
| Execution | Local. Docker sandbox for generated code (subprocess only by explicit SANDBOX=subprocess). |

---

## L1 — High-level architecture

```
          ┌──────────────┐
 CSV +    │ ORCHESTRATOR │◄──────────── diagnosis → replan (bounded) ──────────┐
 target ─►│ plan/route   │                                                      │
          └──────┬───────┘                                                      │
                 ▼                                                              │
  PROFILER → FEATURE ENG → MODEL SELECTOR → TRAINING & TUNING → METHODOLOGY AUDITOR
                                                                    │
                                     pass & TAS good / budget spent │
                                                                    ▼
                                    (HITL gate if critical) → REPORT WRITER → outputs
 shared layer: run context (data, artifacts) · decision log · MLflow · sandbox · LLM router
```

Design principles

1. **Profiler observes, Auditor judges, Orchestrator acts.** Methodology corrections
   (dedupe, group/time split, dropping leaky columns) happen *only* through
   audit → replan. This keeps the ablations meaningful: removing the Auditor removes
   the corrections.
2. **Evidence first, LLM second.** Every audit check is deterministic and returns numbers.
   The LLM explains the evidence and proposes a route; it cannot create or upgrade a
   finding without numeric support. A rule-based router validates every LLM decision.
3. **Leak-safe by construction.** All preprocessing is inside an sklearn `Pipeline`, so it is
   fit only on training folds. The Auditor still verifies this structurally.
4. **Everything is logged.** Each agent writes decision-log entries (agent, action, reason,
   evidence). The report, model card and UI are built from that log.
5. **Graceful degradation.** No API key → rule-based reasoning. No Docker → subprocess
   sandbox. No MLflow → JSON tracking. The system always runs.

Layers

| Layer | Tech | Folder |
|---|---|---|
| Agent graph | LangGraph `StateGraph`, conditional edges, `interrupt()` for HITL, in-memory checkpointer | `trustml/graph.py`, `trustml/agents/` |
| Audit | pandas / sklearn / LightGBM statistical checks | `trustml/audit/` |
| ML | sklearn Pipelines, XGBoost, LightGBM, Optuna TPE, SHAP | `trustml/ml/` |
| LLM | OpenAI-compatible client to Gemini / Groq / OpenRouter, disk cache, retry + provider failover | `trustml/llm/` |
| Sandbox | Docker (`--network none`, mem/cpu limits) or subprocess with timeout | `trustml/sandbox/` |
| Backend | FastAPI: runs, live events, approvals, artifacts | `api/` |
| UI | Streamlit (themed): upload, live agent view, audit, leaderboard, SHAP, reports | `ui/` |
| Benchmark | datasets, failure injection, baselines, resumable runner, analysis | `benchmark/` |

---

## L2 — Mid-level design

### 1. Shared state (`trustml/state.py`)

LangGraph state is JSON-serialisable; heavy objects (DataFrames, fitted pipelines) live in a
per-run `RunContext` registry keyed by `run_id`.

| Field | Content |
|---|---|
| `run_id`, `target`, `config` | run settings (λ, max iterations, trials, ablation flags, HITL mode, seed) |
| `profile` | task type, column roles, missing, imbalance, duplicates, id/date/group candidates |
| `plan` | split strategy (`stratified`/`kfold`/`group`/`time`), group/time column, `drop_columns`, `dedupe`, regularisation level, excluded model families, engineered features |
| `feature_spec` | numeric / categorical / high-cardinality / datetime / dropped columns, engineered features |
| `candidates` | model specs chosen by the Model Selector (always includes a dummy baseline) |
| `results` | per-model CV mean/std, fold scores, train score, best params |
| `findings` | audit findings: check, severity, weight, evidence, columns, route, message |
| `diagnosis` | LLM interpretation: root cause, routes, actions, critique |
| `leaderboard` | per-model CV, penalty, TAS, rejected flag |
| `iteration`, `history` | iteration counter and per-iteration best TAS / findings |
| `next_step`, `status` | routing decision and run status |
| `decision_log` | append-only list (LangGraph reducer) |
| `approval` | pending / resolved human approval request |
| `artifacts` | paths of produced files |

### 2. Agents (`trustml/agents/`)

| Agent | Deterministic core | LLM role (optional) |
|---|---|---|
| **Orchestrator** | init plan + budget; after audit: stop / replan / HITL decision; applies corrective actions to `plan`; enforces `max_iterations` and improvement threshold ε | ReAct-style: reads state summary + diagnosis, proposes `next_agent` + actions; validated against routing table |
| **Data Profiler** | task-type detection, column roles (numeric, categorical, high-card, datetime, id-like, text), missingness, imbalance, exact duplicates, group candidates (repeated entity keys), date columns, outliers; holdout split according to `plan` | flags semantically suspicious column names |
| **Feature Engineering** | `ColumnTransformer`: median-impute + scale numeric; one-hot low-card; `TargetEncoder` (cross-fitted) high-card; date parts; drops id/leaky columns; safe engineered features (log1p of skewed, ratios) | picks engineered features from a safe menu |
| **Model Selector** | registry: dummy, logistic/ridge, random forest, XGBoost, LightGBM; size/type rules | picks 3 candidates + justification |
| **Training & Tuning** | CV splitter from plan; Optuna TPE per candidate (n trials, timeout); final `cross_validate` with train scores; MLflow logging | — |
| **Methodology Auditor** | 7 checks (below) → findings with severity + evidence | interprets evidence, writes diagnosis, Reflexion-style self-critique pass |
| **Report Writer** | refit best model, holdout metrics, plots, SHAP, audit report, model card, decision log, reproducible script (verified in sandbox), `model.joblib` | executive summary from logged facts |

### 3. Methodology Auditor checks (`trustml/audit/checks.py`)

| Check | Method | Severity rule (defaults, configurable) | Route |
|---|---|---|---|
| Target leakage | normalised mutual information + single-feature CV score (shallow tree) | single-feature AUC ≥ 0.97 / R² ≥ 0.95 → critical; ≥ 0.90 / 0.85 and ≥ 97% of full model → high | Feature Eng (drop column) |
| Train/test distribution | adversarial validation (LightGBM train vs holdout) | AUC ≥ 0.80 → medium, ≥ 0.90 → high; reports top drifting features | Profiler |
| Duplicate leakage | row hashing (exact) + rounded hashing (near-dup) within train folds and across train/holdout | holdout rows seen in train ≥ 1% → high, ≥ 5% → critical | Profiler (dedupe) |
| Preprocessing leakage | (a) structural: every estimator is a `Pipeline` fit inside CV; (b) data: numeric feature that is constant within a categorical's groups and ≈ full-data target mean of those groups | (a) fail → critical; (b) corr ≥ 0.98 → critical | Feature Eng |
| Temporal leakage | if date-like column and split ≠ time: CV score random vs time-ordered | relative drop ≥ 5% → high | Profiler (time split) |
| CV scheme | imbalance without stratification; repeated entity column without group CV (score random vs group) | missing stratification → medium; group drop ≥ 5% → high | Profiler (group split) |
| Over/under-fitting | train–val gap; best vs dummy baseline | gap ≥ 0.10 → medium, ≥ 0.20 → high; lift < 0.02 → medium (weak features) | Training / Feature Eng |

Severity weights: none 0 · low 0.01 · medium 0.03 · high 0.08 · critical 0.20 + reject.
Dataset-level findings apply to every model; over/under-fitting is per model.

### 4. Routing and termination (`trustml/agents/orchestrator.py`)

```
after audit:
  if auditor disabled or replanning disabled            → report
  if no finding ≥ medium and best TAS > baseline TAS     → report
  if iteration ≥ max_iterations or ΔTAS < ε (no new fix) →
        critical unresolved ? HITL gate : report best audited model
  else → apply actions, route to earliest responsible agent, re-run downstream
```

| Diagnosis | Route | Action applied to plan |
|---|---|---|
| weak/noisy features | Feature Eng | add engineered features, drop low-importance |
| wrong model family | Model Selector | exclude tried families, propose new ones |
| invalid split / leakage | Profiler + Feature Eng | dedupe, group/time split, drop leaky columns |
| under/overfitting | Training | regularisation level up/down, smaller search space |
| critical unresolved | HITL gate | user approves override or stops |

HITL also triggers before dropping > 20% of rows (dedupe). In the API this uses LangGraph
`interrupt()`; in the benchmark a policy (`auto_reject`/`auto_approve`) answers automatically.

### 5. LLM router (`trustml/llm/`)

- Providers via the `openai` SDK with different `base_url`s: Gemini (OpenAI-compatible
  endpoint), Groq, OpenRouter. Order and model names come from `.env`.
- `complete_json(system, user, schema_hint)` → parsed dict; retry with backoff on 429/5xx,
  then next provider; on total failure returns `None` and the caller uses its rule-based path.
- SHA-256 disk cache (prompt + model) so re-runs and benchmarks are cheap and reproducible.
- Usage counters (calls, tokens, cost estimate) per run.

### 6. Sandbox (`trustml/sandbox/`)

`Sandbox.run(code, files, timeout) → (exit_code, stdout, stderr)`.
`DockerSandbox` runs image `trustml-sandbox` with `--network none --memory 2g --cpus 2`, work
dir mounted. `SubprocessSandbox` runs the same script with a timeout. Used for (1) the
single-LLM baseline's generated code and (2) verifying the reproducible training script.

### 7. Backend + UI

FastAPI (`api/main.py`): `POST /api/runs`, `GET /api/runs`, `GET /api/runs/{id}`,
`GET /api/runs/{id}/events?after=n`, `POST /api/runs/{id}/approval`,
`GET /api/runs/{id}/artifacts/{name}`, `GET /api/health`.
Runs execute in background threads; events stream from the run context.

Streamlit (`ui/app.py`): upload & preview, target picker with auto task detection, run settings,
live agent-graph with the active agent highlighted, decision-log timeline, tabs for Profile,
Audit, Leaderboard, Iterations, Explainability, Report & downloads, plus a Benchmark page.

### 8. Benchmark (`benchmark/`)

- `datasets.py`: cached loaders (OpenML / sklearn), row cap for speed.
- `inject.py`: `target_leakage` (noisy copy of the label under a neutral name),
  `duplicates` (30% rows duplicated, part near-duplicates), `preprocessing_leakage`
  (full-data target encoding of a high-cardinality column). Each returns ground truth.
- `systems.py`: `trustml`, `trustml_no_auditor`, `trustml_no_replan`, `linear_pipeline`,
  `single_llm`, `flaml`, `autogluon` (if installed).
- `run.py`: datasets × variants × seeds × systems → `results.jsonl`; resumable, parallel.
- `analyze.py`: detection recall / precision / FPR, score inflation
  (`reported(leaky) − reported(clean)`), metrics, TAS, iterations, runtime, LLM calls →
  markdown/CSV tables and charts (mean ± std over seeds).

### 9. Build order

1. Config, state, LLM router, sandbox, run context, decision log
2. ML core (preprocessing, models, splits, tuning, explain)
3. Agents + audit checks + LangGraph graph
4. Report writer, FastAPI, Streamlit
5. Benchmark (datasets, injection, baselines, runner, analysis)
6. Tests + end-to-end smoke runs (rule mode, then LLM mode when keys are added)
