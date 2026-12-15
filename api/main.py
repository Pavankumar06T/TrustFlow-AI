"""FastAPI backend: start runs, stream their decision log, answer approvals, serve artifacts.

    uvicorn api.main:app --port 8000
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ValidationError

from trustml import __version__
from trustml import settings_store
from trustml.config import ROOT, RunConfig, get_settings
from trustml.errors import SandboxError, TrustMLError
from trustml.llm import LLMClient
from trustml.runner import RunManager, clean, preflight
from trustml.sandbox import docker_status, get_sandbox, sandbox_label

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = FastAPI(title="TrustML API", version=__version__)
manager = RunManager()
UPLOADS = get_settings().outputs_dir / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
ARTIFACT_NAMES = {"model.joblib", "train_pipeline.py", "audit_report.md", "model_card.md", "leaderboard.csv",
                  "decision_log.json", "shap_importance.png", "dataset_used.csv", "snapshot.json"}


class Approval(BaseModel):
    approved: bool
    note: str = ""


class ProviderUpdate(BaseModel):
    api_key: str | None = None   # None = keep, "" = remove
    model: str | None = None


class LLMSettingsUpdate(BaseModel):
    providers: dict[str, ProviderUpdate] = {}
    order: list[str] | None = None
    persist: bool = True


LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


def local_only(request: Request) -> None:
    """Key management is only allowed from this machine (unless explicitly enabled for Docker)."""
    host = request.client.host if request.client else ""
    if host not in LOCAL_HOSTS and not get_settings().allow_remote_settings:
        raise HTTPException(403, "Settings can only be changed from the computer running TrustML.")


@app.get("/api/settings/llm", dependencies=[Depends(local_only)])
def get_llm_settings():
    return settings_store.llm_view()


@app.put("/api/settings/llm", dependencies=[Depends(local_only)])
def put_llm_settings(body: LLMSettingsUpdate):
    try:
        return settings_store.apply_llm_update({k: v.model_dump() for k, v in body.providers.items()},
                                               body.order, body.persist)
    except settings_store.SettingsError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/settings/llm/test", dependencies=[Depends(local_only)])
def test_llm_settings():
    return settings_store.test_providers()


@app.get("/api/health")
def health():
    llm = LLMClient()
    s = get_settings()
    llm_problem = None if llm.available else "No LLM provider has an API key: add one on the Settings page."
    try:
        get_sandbox()
        sandbox_problem = None
    except SandboxError as exc:
        sandbox_problem = str(exc)
    return {"version": __version__,
            "llm": {"available": llm.available, "providers": [p[0] for p in llm.providers()],
                    "models": {p[0]: p[2] for p in llm.providers()}},
            "docker": docker_status(),
            "sandbox": sandbox_label(),
            "mlflow": s.mlflow_enabled,
            "llm_problem": llm_problem,          # stops every run
            "sandbox_problem": sandbox_problem,  # stops runs that verify the generated script
            "problems": preflight(RunConfig())}


@app.post("/api/runs")
async def create_run(file: UploadFile = File(...), target: str = Form(...), config: str = Form("{}")):
    try:
        cfg = RunConfig(**json.loads(config or "{}"))
    except (ValidationError, json.JSONDecodeError) as exc:
        raise HTTPException(400, f"Invalid config: {exc}") from exc
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(file.filename or "data.csv").name)
    path = UPLOADS / f"{uuid.uuid4().hex[:8]}_{name}"
    path.write_bytes(await file.read())
    try:
        cols = pd.read_csv(path, nrows=5).columns
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Could not read CSV: {exc}") from exc
    if target not in cols:
        raise HTTPException(400, f"Target column '{target}' not in CSV columns.")
    try:
        run_id = manager.start(path, target, cfg, dataset_name=Path(name).stem)
    except TrustMLError as exc:
        raise HTTPException(400, f"Cannot start the run ({exc.component}): {exc}") from exc
    return {"run_id": run_id}


@app.get("/api/runs")
def list_runs():
    return clean(manager.list())


@app.get("/api/runs/{run_id}")
def get_run(run_id: str, after: int = 0):
    snap = manager.snapshot(run_id, events_after=max(0, after))
    if snap is None:
        raise HTTPException(404, "Unknown run")
    return snap


@app.post("/api/runs/{run_id}/approval")
def approve(run_id: str, body: Approval):
    if manager.get(run_id) is None:
        raise HTTPException(404, "Run not active (server restarted?)")
    try:
        manager.resume(run_id, body.approved, body.note)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"ok": True}


@app.post("/api/runs/{run_id}/cancel")
def cancel(run_id: str):
    if manager.get(run_id) is None:
        raise HTTPException(404, "Run not active")
    manager.cancel(run_id)
    return {"ok": True}


@app.get("/api/runs/{run_id}/artifacts/{name}")
def artifact(run_id: str, name: str):
    if name not in ARTIFACT_NAMES or not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise HTTPException(404, "Unknown artifact")
    path = get_settings().runs_dir / run_id / name
    if not path.exists():
        raise HTTPException(404, "Artifact not produced")
    return FileResponse(path, filename=name)


@app.get("/api/benchmark")
def benchmark():
    out = ROOT / "results" / "benchmark"
    res = {"available": (out / "results.jsonl").exists()}
    if res["available"]:
        from benchmark.analyze import analyze, load_results

        try:
            res["report_md"] = analyze(out)
        except Exception as exc:  # noqa: BLE001
            res["report_md"] = f"Analysis failed: {exc}"
        df = load_results(out)
        res["runs"] = clean(df.drop(columns=[c for c in ("detected", "corrections") if c in df.columns])
                            .to_dict(orient="records"))
        for name in ("detection.csv", "inflation_runs.csv"):
            p = out / name
            if p.exists():
                res[name.split(".")[0]] = clean(pd.read_csv(p).to_dict(orient="records"))
    return res
