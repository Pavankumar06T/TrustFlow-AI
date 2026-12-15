"""TrustML: leakage-aware multi-agent AutoML."""
from trustml.config import AuditThresholds, RunConfig, get_settings

__version__ = "0.1.0"
__all__ = ["RunConfig", "AuditThresholds", "get_settings", "run_pipeline"]


def run_pipeline(*args, **kwargs):
    from trustml.runner import run_pipeline as _run

    return _run(*args, **kwargs)
