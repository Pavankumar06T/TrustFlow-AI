"""Experiment tracking with MLflow's client API (thread-safe, no global active run).

If tracking is switched on and MLflow fails, the run stops (TrackingError). Switching it off
(MLFLOW_ENABLED=false or track_mlflow=False) is an explicit choice.
"""
from __future__ import annotations

import math
import threading
from typing import Any

from trustml.config import get_settings
from trustml.errors import TrackingError

_lock = threading.Lock()


class Tracker:
    def __init__(self, run_id: str, enabled: bool = True):
        self.run_id = run_id
        self.enabled = False
        self._client = None
        self._exp_id = None
        self._parent = None
        if not (enabled and get_settings().mlflow_enabled):
            return
        try:
            import mlflow
            from mlflow.tracking import MlflowClient

            with _lock:
                mlflow.set_tracking_uri(get_settings().tracking_uri)
                self._client = MlflowClient(get_settings().tracking_uri)
                exp = self._client.get_experiment_by_name("trustml")
                self._exp_id = exp.experiment_id if exp else self._client.create_experiment("trustml")
            self._parent = self._client.create_run(
                self._exp_id, run_name=f"pipeline-{run_id}", tags={"trustml.run_id": run_id}
            ).info.run_id
            self.enabled = True
        except Exception as exc:  # noqa: BLE001
            self._fail("MLflow tracking could not start", exc)

    def _fail(self, what: str, exc: Exception) -> None:
        raise TrackingError(f"{what}: {type(exc).__name__}: {exc}") from exc

    def log_candidate(self, iteration: int, model: str, params: dict[str, Any], metrics: dict[str, float]) -> None:
        if not self.enabled:
            return
        try:
            child = self._client.create_run(
                self._exp_id,
                run_name=f"{self.run_id}-it{iteration}-{model}",
                tags={"mlflow.parentRunId": self._parent, "trustml.run_id": self.run_id,
                      "iteration": str(iteration), "model": model},
            ).info.run_id
            for k, v in params.items():
                self._client.log_param(child, k, str(v)[:250])
            for k, v in metrics.items():
                if v is not None and not (isinstance(v, float) and math.isnan(v)):
                    self._client.log_metric(child, k, float(v))
            self._client.set_terminated(child)
        except Exception as exc:  # noqa: BLE001
            self._fail("MLflow logging failed", exc)

    def log_final(self, metrics: dict[str, Any], params: dict[str, Any]) -> None:
        if not self.enabled:
            return
        try:
            for k, v in params.items():
                self._client.log_param(self._parent, k, str(v)[:250])
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
                    self._client.log_metric(self._parent, k, float(v))
            self._client.set_terminated(self._parent)
        except Exception as exc:  # noqa: BLE001
            self._fail("MLflow logging failed", exc)
