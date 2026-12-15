"""Tests: each seeded failure is detected and repaired, clean data raises no leakage
alarm, the human-approval interrupt works, and helpers behave."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from trustml.config import RunConfig
from trustml.llm.client import extract_json
from trustml.runner import PipelineRun, run_pipeline
from trustml.sandbox import SubprocessSandbox

FAST = dict(use_llm=False, n_trials=0, explain=False, verify_code=False, track_mlflow=False, max_iterations=4,
            hitl="auto", cv_folds=3)


def clf_data(n=1200, seed=0) -> pd.DataFrame:
    X, y = make_classification(n_samples=n, n_features=8, n_informative=4, random_state=seed)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(8)])
    df["segment"] = np.random.default_rng(seed).choice(list("ABCD"), size=n)
    df["label"] = np.where(y == 1, "yes", "no")
    return df


def alarms(snap: dict, checks: set[str]) -> list[dict]:
    out = []
    for it in snap["state"]["audit_log"]:
        out += [f for f in it["findings"] if f["check"] in checks and f["severity"] in ("medium", "high", "critical")]
    return out


def test_target_leak_detected_and_removed():
    df = clf_data()
    y = (df["label"] == "yes").astype(float)
    df["leaky"] = y + np.random.default_rng(1).normal(0, 0.05, len(df))
    snap = run_pipeline(df, "label", RunConfig(**FAST))
    assert snap["status"] == "finished"
    assert any("leaky" in a["columns"] for a in alarms(snap, {"target_leakage"}))
    assert "leaky" in snap["state"]["plan"]["drop_columns"]
    assert snap["state"]["final"]["status"] in ("completed", "completed_warnings")
    assert snap["state"]["final"]["cv_score"] < 0.995


def test_duplicates_detected_and_deduplicated():
    df = clf_data()
    df = pd.concat([df, df.sample(frac=0.15, random_state=0)]).sort_index().reset_index(drop=True)
    snap = run_pipeline(df, "label", RunConfig(**FAST))
    assert alarms(snap, {"duplicate_leakage"})
    assert snap["state"]["plan"]["dedupe"] is True
    last = snap["state"]["audit_log"][-1]["findings"]
    assert not [f for f in last if f["check"] == "duplicate_leakage" and f["severity"] in ("high", "critical")]


def test_presplit_target_encoding_detected():
    df = clf_data(1500)
    rng = np.random.default_rng(3)
    df["shop"] = "s" + pd.Series(rng.integers(0, 180, len(df))).astype(str)
    y = (df["label"] == "yes").astype(float)
    df["shop_te"] = y.groupby(df["shop"]).transform("mean")
    snap = run_pipeline(df, "label", RunConfig(**FAST))
    found = alarms(snap, {"preprocessing_leakage"})
    assert any("shop_te" in a["columns"] for a in found)
    assert "shop_te" in snap["state"]["plan"]["drop_columns"]


def test_clean_data_has_no_leakage_alarm():
    snap = run_pipeline(clf_data(seed=5), "label", RunConfig(**FAST))
    assert not alarms(snap, {"target_leakage", "duplicate_leakage", "preprocessing_leakage"})
    assert snap["state"]["final"]["best_model"] is not None


def test_group_structure_switches_to_group_split():
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(60):
        age, base = rng.integers(30, 80), rng.normal(0, 3)
        for _ in range(15):
            rows.append({"patient_id": pid, "age": age + rng.normal(0, 0.1), "w": base + rng.normal(0, 0.1),
                         "noise": rng.normal(), "score": 2 * base + 0.05 * age + rng.normal(0, 0.3)})
    snap = run_pipeline(pd.DataFrame(rows), "score", RunConfig(**FAST))
    assert any(a["check"] == "cv_scheme" for a in alarms(snap, {"cv_scheme"}))
    assert snap["state"]["plan"]["split"] == "group"


def test_regression_pipeline_runs():
    X, y = make_regression(n_samples=600, n_features=6, noise=10, random_state=0)
    df = pd.DataFrame(X, columns=list("abcdef")).assign(target=y)
    snap = run_pipeline(df, "target", RunConfig(**FAST))
    assert snap["state"]["task"] == "regression"
    assert snap["state"]["final"]["holdout_score"] > 0.5


def test_no_auditor_ablation_is_fooled():
    df = clf_data()
    df["leaky"] = (df["label"] == "yes").astype(float)
    snap = run_pipeline(df, "label", RunConfig(**{**FAST, "use_auditor": False}))
    assert snap["state"]["final"]["status"] == "unaudited"
    assert snap["state"]["final"]["cv_score"] > 0.99


def test_interactive_approval_interrupt_and_resume():
    df = clf_data(800)
    df = pd.concat([df, df.sample(frac=0.5, random_state=0)]).reset_index(drop=True)  # >20% rows to drop
    run = PipelineRun("label", RunConfig(**{**FAST, "hitl": "interactive"}), df=df)
    run.start()
    assert run.status == "awaiting_approval"
    assert run.pending["kind"] == "dedupe"
    run.resume(True)
    assert run.status == "finished"
    assert run.values()["plan"]["dedupe"] is True


def test_run_manager_background_approval(tmp_path):
    """Same path as the API: background thread, interrupt, resume from another thread."""
    import time

    from trustml.runner import RunManager

    df = clf_data(800)
    df = pd.concat([df, df.sample(frac=0.5, random_state=0)]).reset_index(drop=True)
    path = tmp_path / "dups.csv"
    df.to_csv(path, index=False)
    mgr = RunManager()
    rid = mgr.start(path, "label", RunConfig(**{**FAST, "hitl": "interactive"}), "dups")

    def wait(states, timeout=180):
        t = time.time()
        while mgr.get(rid).status not in states:
            assert time.time() - t < timeout, f"stuck in {mgr.get(rid).status}"
            time.sleep(0.5)

    wait({"awaiting_approval", "error", "finished"})
    assert mgr.get(rid).status == "awaiting_approval"
    mgr.resume(rid, approved=True)
    with pytest.raises(RuntimeError):
        mgr.resume(rid, approved=True)  # second click is rejected
    wait({"finished", "error"})
    assert mgr.get(rid).status == "finished"
    assert mgr.snapshot(rid)["state"]["plan"]["dedupe"] is True


def test_llm_paths_with_guardrails(monkeypatch):
    """Exercise every agent's LLM branch with a scripted fake LLM. The fake tries to downgrade a
    critical finding and proposes invalid models/features; the guardrails must reject those."""
    import json as _json

    from trustml.llm.client import LLMClient

    def fake(self, system, user, **kw):
        if "Data Profiler" in system:
            return {"suspicious_columns": [{"column": "leaky", "reason": "derived from outcome"},
                                           {"column": "ghost", "reason": "not a column"}], "notes": "checked"}
        if "Feature Engineering" in system:
            return {"features": [{"op": "log1p", "col": "x0"}, {"op": "exec", "code": "rm -rf"}], "reason": "r"}
        if "Model Selector" in system:
            return {"candidates": [{"family": "random_forest", "reason": "robust"}, {"family": "gpt_model"}]}
        if "Methodology Auditor of" in system:
            ids = [f["id"] for f in _json.loads(user)["findings"]]
            return {"summary": "LLM summary", "root_causes": [{"finding_ids": ids[:1], "explanation": "e",
                                                               "route": "feature_engineering"}],
                    "severity_adjustments": [{"finding_id": i, "new_severity": "none", "justification": "x"} for i in ids],
                    "confidence": 0.9}
        if "Reflexion" in system:
            return {"issues": ["verified"], "summary": "Critiqued summary", "root_causes": [],
                    "severity_adjustments": [], "confidence": 0.8}
        if "Orchestrator" in system:
            cands = _json.loads(user)["candidate_findings"]
            return {"thought": "fix leaks first", "act_on": [], "finish": True, "reason": "LLM wants to stop"}
        if "Report Writer" in system:
            return {"executive_summary": "LLM executive summary", "limitations": ["one split"]}
        return None

    monkeypatch.setattr(LLMClient, "available", property(lambda self: True))
    monkeypatch.setattr(LLMClient, "providers", lambda self: [("fake", "k", "m")])
    monkeypatch.setattr(LLMClient, "complete_json", fake)
    df = clf_data()
    df["leaky"] = (df["label"] == "yes").astype(float) + np.random.default_rng(1).normal(0, 0.05, len(df))
    snap = run_pipeline(df, "label", RunConfig(**{**FAST, "use_llm": True, "explain": False}))
    st_ = snap["state"]
    assert snap["status"] == "finished"
    # critical finding could not be downgraded and the LLM's "finish" was overridden -> leak removed
    assert "leaky" in st_["plan"]["drop_columns"]
    assert all(c["family"] in ("dummy", "random_forest") for c in st_["candidates"])
    assert st_["final"]["executive_summary"] == "LLM executive summary"
    assert st_["profile"]["llm_notes"]["suspicious_columns"] == [{"column": "leaky", "reason": "derived from outcome"}]
    assert any(e["llm"] for e in snap["events"])


def test_stop_running_and_waiting_runs(tmp_path):
    """Stop while training (thread running) and while waiting for approval (no thread)."""
    import time

    from trustml.runner import RunManager

    mgr = RunManager()
    big = clf_data(3000)
    path = tmp_path / "big.csv"
    big.to_csv(path, index=False)
    rid = mgr.start(path, "label", RunConfig(**{**FAST, "n_trials": 50, "tune_timeout": 120}), "big")
    t = time.time()
    while mgr.get(rid).ctx.current_agent != "training":
        assert time.time() - t < 120
        time.sleep(0.2)
    mgr.cancel(rid)
    t = time.time()
    while mgr.get(rid).status == "running":
        assert time.time() - t < 90, "did not stop"
        time.sleep(0.3)
    assert mgr.get(rid).status == "cancelled"
    assert any(e["action"] == "Run stopped by user" for e in mgr.snapshot(rid)["events"])

    dups = clf_data(800)
    dups = pd.concat([dups, dups.sample(frac=0.5, random_state=0)]).reset_index(drop=True)
    p2 = tmp_path / "dups.csv"
    dups.to_csv(p2, index=False)
    rid2 = mgr.start(p2, "label", RunConfig(**{**FAST, "hitl": "interactive"}), "dups")
    t = time.time()
    while mgr.get(rid2).status != "awaiting_approval":
        assert time.time() - t < 180
        time.sleep(0.3)
    mgr.cancel(rid2)
    assert mgr.get(rid2).status == "cancelled"
    with pytest.raises(RuntimeError):
        mgr.resume(rid2, approved=True)


def test_extract_json():
    assert extract_json('noise ```json\n{"a": 1}\n``` tail') == {"a": 1}
    assert extract_json('Sure! {"x": {"y": [1, 2]}} done') == {"x": {"y": [1, 2]}}
    assert extract_json("no json") is None


def test_subprocess_sandbox_timeout_and_output():
    sbx = SubprocessSandbox()
    ok = sbx.run("print('RESULT 42')", timeout=60)
    assert ok.ok and "RESULT 42" in ok.stdout
    slow = sbx.run("import time; time.sleep(5)", timeout=1)
    assert slow.timed_out


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
