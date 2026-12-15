"""Fail-loudly behaviour: every broken component stops the run with a clear error; there are
no fallbacks. All LLM providers here are fakes; no test can reach a real provider."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import make_classification

from trustml.config import RunConfig, get_settings
from trustml.errors import PreflightError, SandboxError
from trustml.llm.client import LLMClient, ProviderFailure
from trustml.runner import PipelineRun, preflight, run_pipeline

FAST = dict(use_llm=False, n_trials=0, explain=False, verify_code=False, track_mlflow=False, max_iterations=4,
            hitl="auto", cv_folds=3)


def data(n=900, leak=False) -> pd.DataFrame:
    X, y = make_classification(n_samples=n, n_features=6, n_informative=3, random_state=0)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    df["label"] = np.where(y == 1, "yes", "no")
    if leak:
        df["leaky"] = y + np.random.default_rng(1).normal(0, 0.05, n)
    return df


def agent_answer(system: str, user: str) -> dict:
    """What a well-behaved LLM would answer for each agent prompt."""
    if "Data Profiler" in system:
        return {"suspicious_columns": [], "notes": "nothing suspicious by name"}
    if "Feature Engineering" in system:
        return {"features": [], "reason": "no new features needed"}
    if "Model Selector" in system:
        return {"candidates": [{"family": "linear", "reason": "small data"},
                               {"family": "random_forest", "reason": "non-linear"}]}
    if "Methodology Auditor of" in system or "Reflexion" in system:
        ids = [f["id"] for f in json.loads(user)["findings"]]
        return {"summary": "diagnosis", "issues": [], "confidence": 0.9,
                "root_causes": [{"finding_ids": ids[:1], "explanation": "e", "route": "feature_engineering"}],
                "severity_adjustments": []}
    if "Orchestrator" in system:
        cands = json.loads(user)["candidate_findings"]
        return {"thought": "fix what the audit found", "act_on": [c["id"] for c in cands], "finish": False}
    if "Report Writer" in system:
        return {"executive_summary": "A summary written by the fake LLM for testing.", "limitations": ["x"]}
    raise AssertionError(f"unexpected prompt: {system[:60]}")


@pytest.fixture
def fake_llm(monkeypatch):
    """Configure fake providers; returns a dict the test fills with call_provider behaviour."""
    monkeypatch.setattr(get_settings(), "llm_cache", False)
    box = {"providers": [("gemini", "k1", "fake-model")], "behaviour": None}
    monkeypatch.setattr(LLMClient, "providers", lambda self: box["providers"])

    def call(self, name, key, model, messages, temperature, max_tokens):
        return box["behaviour"](name, messages[0]["content"], messages[1]["content"])

    monkeypatch.setattr(LLMClient, "call_provider", call)
    return box


def test_run_without_llm_key_is_refused_before_starting():
    with pytest.raises(PreflightError, match="LLM"):
        PipelineRun("label", RunConfig(**{**FAST, "use_llm": True}), df=data())


def test_llm_outage_stops_the_run_with_the_provider_error(fake_llm):
    def down(name, system, user):
        raise ProviderFailure("server unavailable: Error code: 503 (gave up after 4 attempts)")

    fake_llm["behaviour"] = down
    snap = run_pipeline(data(), "label", RunConfig(**{**FAST, "use_llm": True}))
    assert snap["status"] == "error"
    assert "503" in snap["error"] and "LLMError" in snap["error"]
    assert snap["error_info"]["agent"] == "profiler"          # failed at the first LLM call, within seconds
    assert not (snap["state"].get("final") or {})               # no model, no report


def test_invalid_llm_answer_is_retried_once_then_fails(fake_llm):
    fake_llm["behaviour"] = lambda name, system, user: ('{"unexpected": true}', "stop")
    snap = run_pipeline(data(), "label", RunConfig(**{**FAST, "use_llm": True}))
    assert snap["status"] == "error" and "failed validation twice" in snap["error"]
    assert any(e["action"] == "LLM answer rejected by guardrails" for e in snap["events"])


def test_provider_failover_is_visible(fake_llm):
    fake_llm["providers"] = [("gemini", "k1", "model-a"), ("groq", "k2", "model-b")]

    def behaviour(name, system, user):
        if name == "gemini":
            raise ProviderFailure("rate limited: Error code: 429 (gave up after 4 attempts)")
        return json.dumps(agent_answer(system, user)), "stop"

    fake_llm["behaviour"] = behaviour
    snap = run_pipeline(data(leak=True), "label", RunConfig(**{**FAST, "use_llm": True}))
    assert snap["status"] == "finished", snap["error"]
    failovers = [e for e in snap["events"] if e["action"] == "LLM failover"]
    assert failovers and "429" in failovers[0]["reason"] and "groq" in failovers[0]["reason"]
    assert snap["llm_usage"]["failovers"] >= 1
    assert "leaky" in snap["state"]["plan"]["drop_columns"]


def test_crashing_audit_check_stops_the_run(monkeypatch):
    from trustml.audit import checks

    def boom(d):
        raise ValueError("broken check")

    monkeypatch.setattr(checks, "ALL_CHECKS", [("duplicate_leakage", boom)] + checks.ALL_CHECKS[2:])
    snap = run_pipeline(data(), "label", RunConfig(**FAST))
    assert snap["status"] == "error"
    assert "Duplicate leakage" in snap["error"] and "broken check" in snap["error"]


class _Broken(BaseEstimator, ClassifierMixin):
    def fit(self, X, y):
        raise RuntimeError("estimator exploded")


def test_model_that_fails_to_train_stops_the_run(monkeypatch):
    from trustml.ml import models

    fam = models.FAMILIES["linear"]
    broken = models.Family("linear", fam.label, fam.kind, lambda t, p, s, n: _Broken(), fam.space, fam.defaults)
    monkeypatch.setitem(models.FAMILIES, "linear", broken)
    snap = run_pipeline(data(), "label", RunConfig(**FAST))
    assert snap["status"] == "error" and "estimator exploded" in snap["error"]
    assert snap["error_info"]["agent"] == "training"


def test_missing_docker_is_an_error_not_a_silent_subprocess(monkeypatch):
    from trustml import sandbox

    monkeypatch.setattr(get_settings(), "sandbox", "docker")
    monkeypatch.setattr(sandbox, "docker_status", lambda: {"daemon": False, "image": False,
                                                           "reason": "Docker daemon not running"})
    with pytest.raises(SandboxError, match="Docker daemon not running"):
        sandbox.get_sandbox()
    assert any("Docker" in p for p in preflight(RunConfig(**{**FAST, "verify_code": True})))
    assert sandbox.sandbox_label() == "unavailable"



def test_no_fallback_setting_exists():
    from trustml import config

    assert not hasattr(config, "fallbacks_allowed")
    assert "allow_fallbacks" not in config.Settings.model_fields
