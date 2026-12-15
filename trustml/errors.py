"""Errors raised when something goes wrong.

TrustML fails loudly: there are no degraded fallback paths. When a component fails
(LLM, sandbox, tracking, an audit check, a model, ...) the run stops with one of these.
"""
from __future__ import annotations


class TrustMLError(RuntimeError):
    """Base class. `component` tells the UI which part of the system failed."""

    component = "pipeline"


class LLMError(TrustMLError):
    component = "LLM"


class SandboxError(TrustMLError):
    component = "sandbox"


class TrackingError(TrustMLError):
    component = "experiment tracking"


class AuditCheckError(TrustMLError):
    component = "Methodology Auditor"


class TrainingError(TrustMLError):
    component = "training"


class ReportError(TrustMLError):
    component = "Report Writer"


class PreflightError(TrustMLError):
    component = "preflight"
