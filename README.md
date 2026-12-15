# TrustML: Leakage-Aware Multi-Agent AutoML

TrustML is an autonomous multi-agent system. You give it a CSV and a target column, and it profiles the data, engineers features, selects, trains and tunes models, **audits its own methodology for leakage**, repairs what it finds by routing each problem back to the agent responsible, and ranks models by a **Trust-Adjusted Score (TAS)**, so a leaky model can never win.

```
TAS(model) = CV score − λ · Σ severity weights of audit findings
a critical finding rejects the model regardless of its score
```

The design follows [docs/PLAN.md](docs/PLAN.md), which goes from the idea to the high-level and then the mid-level design.

## Architecture

```
          ┌──────────────┐
 CSV +    │ ORCHESTRATOR │◄──────── diagnosis → replan (bounded, max N iterations) ───────┐
 target ─►│ plan / route │                                                                │
          └──────┬───────┘                                                                │
                 ▼                                                                        │
  DATA PROFILER → FEATURE ENG. → MODEL SELECTOR → TRAINING & TUNING → METHODOLOGY AUDITOR ┘
                                                                         │ passed / budget spent
                                               (human approval gate) ◄───┤
                                                                         ▼
                                                REPORT WRITER → model, audit report, model card,
                                                                SHAP, decision log, reproducible script
 shared layer: decision log · MLflow · Docker sandbox · LLM router (Gemini → Groq → OpenRouter)
```

| Agent | What it does |
|---|---|
| **Orchestrator** | Builds the task graph, routes on the Auditor's diagnosis, applies corrective actions, enforces the iteration budget and stopping rule, asks a human before risky actions. The LLM reasons ReAct-style; rules define which choices are valid. |
| **Data Profiler** | Detects the task, profiles columns (ID-like, dates, entity keys, missing values, duplicates, imbalance), materialises the plan (dedupe, split). |
| **Feature Engineering** | Leak-safe sklearn `Pipeline`: every imputer, scaler and encoder is fit inside CV folds. Engineered features come from a fixed safe menu. |
| **Model Selector** | Picks candidate families (linear, RF, Extra Trees, XGBoost, LightGBM, HistGB) plus a dummy baseline. |
| **Training & Tuning** | Cross-validation + Optuna TPE search, logged to MLflow. |
| **Methodology Auditor** | 7 deterministic checks with numeric evidence, then an LLM diagnosis and a Reflexion-style self-critique. The LLM can never create a finding or raise a severity. |
| **Report Writer** | Holdout metrics, SHAP, audit report, model card, decision log, and a standalone training script that is re-run in the sandbox to verify reproducibility. |

### Auditor checks

| Check | Method | Fix routed to |
|---|---|---|
| Target leakage | mutual information + single-feature model score | Feature Eng. (drop column) |
| Duplicate leakage | exact + near-duplicate row hashing within train and across train/holdout | Profiler (dedupe, with approval if >20% of rows) |
| Preprocessing leakage | pipeline inspection + "feature equals full-data target mean of a grouping column" | Feature Eng. (drop column) |
| Temporal leakage | past→future split vs random split of the same size | Profiler (time split) |
| Validation scheme | entity keys: group CV vs random CV; imbalance without stratification | Profiler (group / stratified split) |
| Distribution shift | adversarial validation (train vs holdout classifier) | Profiler (review) |
| Over/under-fitting | train–validation gap; lift over the dummy baseline | Training (regularise) / Feature Eng. |

Default thresholds and severity weights are in [trustml/config.py](trustml/config.py) (`AuditThresholds`, `SEVERITY_WEIGHTS`).

## Setup (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**API keys.** At least one key is required: without one, runs are refused. The easiest way to add them is the app's **⚙️ Settings** page (key, model name, provider order, plus a "Test configured providers" button). Alternatively, copy `.env.example` to `.env`, edit it, and check it with `scripts\check_llm.py`. Free tiers of Gemini (main), Groq and OpenRouter are tried in that order.

How keys are protected:
- The UI only ever receives a masked value (`••••abcd`).
- Keys never appear in run logs, reports or snapshots, and error messages are redacted.
- Keys are validated, so a value cannot inject extra lines into `.env`.
- The settings endpoints accept requests from `localhost` only.
- "Remember" writes the key to `.env`, which is git-ignored; never share that file.

The UI (`.streamlit/config.toml`) and the API both listen on `127.0.0.1` only, and Docker Compose binds its ports to `127.0.0.1` as well. Don't expose the app on a network without adding authentication and HTTPS: anyone who can open the UI can use your keys.

## Failure policy: fail loudly

By default every failure stops the run with a clear message saying which agent and component failed. Nothing is papered over:

| Problem | What happens |
|---|---|
| No LLM key, or every provider fails | The run is refused or stops, with each provider's error (e.g. `gemini (gemini-2.5-flash): server unavailable: 503`) |
| The LLM returns an invalid answer | The answer is sent back once with the reason; if it is still invalid, the run stops |
| An audit check crashes | The run stops, naming the check (a crashed check is never shown as a pass) |
| A model, CV fold or Optuna trial fails | The run stops with the library error |
| Docker is unavailable and the generated script must be verified | The run is refused before any work starts |
| MLflow, SHAP or the reproducibility check fails | The run stops |

Temporary provider errors (429 / 5xx / one timeout) are retried with backoff first. If a backup provider (Groq, OpenRouter) answers instead of the main one, that failover is shown in the run log.

There are no fallback paths: the LLM is never silently replaced by rules, Docker is never silently replaced by an unisolated subprocess, and tracking is never silently switched off.

These explicit choices remain:
- `SANDBOX=subprocess` runs generated code without isolation (the default is `SANDBOX=docker`).
- `MLFLOW_ENABLED=false` turns tracking off.
- The benchmark's `--no-llm` deterministic ablation runs every agent decision by rules.

All three are labelled wherever they apply.

### Docker sandbox

Generated code (the reproducibility script and the single-LLM baseline's code) runs in a container with no network and memory/CPU/PID limits. Start Docker Desktop, then build the image once:

```powershell
.\scripts\build_sandbox.ps1
```

If the daemon or the image is missing, runs that verify the generated script are refused (see the failure policy above). The sidebar shows the sandbox status.

## Run the app

```powershell
.\scripts\start.ps1
# or, in two terminals:
.\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8000
.\.venv\Scripts\python.exe -m streamlit run ui/app.py
```

Then open http://localhost:8501:

- **New run**: upload a CSV or pick a sample dataset from `samples/` (real public data, some with one planted problem). Choose the target, Optuna trials, row cap, λ, iteration budget, approval mode and ablations. If something would stop the run (no LLM key, Docker down), the page says so and the Start button is disabled.
- **Run monitor** shows:
  - the agent pipeline status and LLM call counts;
  - the audit checklist with evidence, corrections applied, and the LLM diagnosis with its self-critique;
  - models and trust-adjusted scores, iterations, the data profile, and explanations (SHAP, confusion matrix);
  - the report with downloads, and a filterable event log.
  It also has Stop, Approve and Reject buttons, and explains failures in plain language.
- **History**, **Benchmark** and **Settings** (LLM keys, models, provider order, connection test).

The UI has light and dark themes; switch them in the app menu at the top right.

API docs: http://localhost:8000/docs. MLflow UI: `.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///outputs/mlflow.db`.

Everything as containers: `docker compose up --build`.

### Use from Python

```python
import pandas as pd
from trustml import RunConfig, run_pipeline

snap = run_pipeline(pd.read_csv("my.csv"), target="label", config=RunConfig(hitl="auto"))  # needs an LLM key
print(snap["state"]["final"]["status_text"], snap["state"]["final"]["tas"])
```

Artifacts are written to `outputs/runs/<run_id>/`.

## Benchmark (seeded failures)

```powershell
.\.venv\Scripts\python.exe -m benchmark.run --no-llm --quick             # smoke test, ~10 min
.\.venv\Scripts\python.exe -m benchmark.run --no-llm --workers 4           # 6 datasets x 4 variants x 3 seeds
.\.venv\Scripts\python.exe -m benchmark.run --llm --datasets credit_g --seeds 0   # agents use the LLM (uses your quota)
.\.venv\Scripts\python.exe -m benchmark.analyze                             # tables + charts
```

- **Datasets**: adult, bank-marketing, credit-g, California housing, electricity (time-ordered), Parkinson's telemonitoring (grouped by patient).
- **Variants**: clean, target leakage, 30% duplicated rows, pre-split target encoding.
- **Systems**: TrustML, ablations (no Auditor, no replanning), linear multi-agent pipeline, single-LLM agent, FLAML, AutoGluon (if installed).
- **Metrics**: detection recall / precision / false-positive rate, score inflation (reported score on corrupted data minus the score on clean data), clean holdout performance, iterations, runtime, LLM calls.

You must choose `--llm` or `--no-llm`. Every result records which mode it used, and the report labels agent systems run without the LLM as "(no LLM)", so they are never mistaken for the full system. The runner is resumable (results append to `results/benchmark/results.jsonl`), so an interrupted run can simply be restarted. `analyze` writes `report.md`, CSV tables and charts. The UI's Benchmark page shows them. The same commands run in Google Colab after `pip install -r requirements.txt`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

The tests cover:
- detection and repair of each failure type, with no false alarms on clean data;
- group-split correction, and the no-Auditor ablation being fooled;
- human-approval interrupt/resume, stopping a run, and key handling;
- the fail-loudly policy: LLM outage, invalid LLM answers, provider failover, a crashing check, a failing model, Docker missing, and the absence of any fallback setting.

Tests blank out the API keys from `.env`, so they never call a real provider.

## Project layout

```
trustml/            core package
  agents/           orchestrator, profiler, feature_engineering, model_selector, training, auditor, reporter
  audit/            checks.py (7 checks), scoring.py (TAS leaderboard)
  ml/               preprocessing, models, splits, tuning, evaluate, profiling
  llm/              OpenAI-compatible router: retries, provider failover, cache
  report/           model card / audit report, reproducible-script generator
  graph.py          LangGraph wiring          runner.py   sync + background runs, HITL resume
  sandbox.py        Docker sandbox            tracking.py MLflow       errors.py  failure types
api/main.py         FastAPI backend
ui/                 Streamlit app (app.py, theme.py, api_client.py)
benchmark/          datasets, failure injection, systems, runner, analysis
docker/             sandbox + app images      tests/  pytest suite
docs/PLAN.md        idea → high level → mid level plan
```

## Design notes

- **Separation of concerns.** The Profiler observes, the Auditor judges, the Orchestrator acts. Methodology corrections happen only through audit → replan, which keeps the ablations meaningful.
- **Evidence first.** Each finding carries numbers. The LLM explains and prioritises, but it may only lower a medium/high severity by one level with a justification, and every LLM decision is validated against rule-defined options.
- **Trusted vs generated code.** The agents' own training code is deterministic library code and runs in-process. Code written by an LLM, or generated for reproduction, runs in the sandbox.
