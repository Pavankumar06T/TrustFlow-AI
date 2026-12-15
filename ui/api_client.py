"""Thin HTTP client for the TrustML FastAPI backend."""
from __future__ import annotations

import json
import os

import requests

API = os.environ.get("TRUSTML_API_URL", "http://127.0.0.1:8000")
TIMEOUT = 15


class ApiError(RuntimeError):
    pass


def _get(path: str, **params):
    try:
        r = requests.get(API + path, params=params, timeout=TIMEOUT)
    except requests.RequestException as exc:
        raise ApiError(f"Backend not reachable at {API} ({exc.__class__.__name__}). "
                       "Start it with: uvicorn api.main:app --port 8000") from exc
    if r.status_code >= 400:
        raise ApiError(r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text)
    return r


def health() -> dict:
    return _get("/api/health").json()


def list_runs() -> list[dict]:
    return _get("/api/runs").json()


def get_run(run_id: str) -> dict:
    return _get(f"/api/runs/{run_id}").json()


def artifact(run_id: str, name: str) -> bytes:
    return _get(f"/api/runs/{run_id}/artifacts/{name}").content


def benchmark() -> dict:
    return _get("/api/benchmark").json()


def start_run(filename: str, data: bytes, target: str, config: dict) -> str:
    try:
        r = requests.post(API + "/api/runs", files={"file": (filename, data, "text/csv")},
                          data={"target": target, "config": json.dumps(config)}, timeout=120)
    except requests.RequestException as exc:
        raise ApiError(f"Backend not reachable at {API}.") from exc
    if r.status_code >= 400:
        raise ApiError(r.json().get("detail", r.text))
    return r.json()["run_id"]


def _send(method: str, path: str, payload: dict | None = None, timeout: float = TIMEOUT):
    try:
        r = requests.request(method, API + path, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise ApiError("Backend not reachable.") from exc
    if r.status_code >= 400:
        try:
            raise ApiError(r.json().get("detail", r.text))
        except ValueError:
            raise ApiError(r.text) from None
    return r.json()


def cancel_run(run_id: str) -> None:
    _send("POST", f"/api/runs/{run_id}/cancel")


def llm_settings() -> dict:
    return _send("GET", "/api/settings/llm")


def save_llm_settings(providers: dict, order: list[str] | None, persist: bool) -> dict:
    return _send("PUT", "/api/settings/llm", {"providers": providers, "order": order, "persist": persist})


def test_llm() -> dict:
    return _send("POST", "/api/settings/llm/test", timeout=120)


def approve(run_id: str, approved: bool, note: str = "") -> None:
    try:
        r = requests.post(API + f"/api/runs/{run_id}/approval", json={"approved": approved, "note": note}, timeout=TIMEOUT)
    except requests.RequestException as exc:
        raise ApiError("Backend not reachable.") from exc
    if r.status_code >= 400:
        raise ApiError(r.json().get("detail", r.text))
