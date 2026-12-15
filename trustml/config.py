"""Global settings (.env) and per-run configuration."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Process-wide settings, read from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # LLM providers (all reached through their OpenAI-compatible endpoints)
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    openrouter_api_key: str | None = None
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    llm_provider_order: str = "gemini,groq,openrouter"
    llm_enabled: bool = True
    llm_cache: bool = True
    llm_timeout: float = 60.0
    llm_max_retries: int = 3          # retries per provider for 429 / 5xx (with backoff)
    llm_max_tokens: int = 4096        # room for "thinking" models to finish their JSON

    # Storage / tracking
    outputs_dir: Path = ROOT / "outputs"
    mlflow_enabled: bool = True
    mlflow_tracking_uri: str | None = None  # default: sqlite file in outputs_dir

    # Sandbox for generated code
    sandbox: Literal["docker", "subprocess"] = "docker"
    sandbox_image: str = "trustml-sandbox:latest"
    sandbox_memory: str = "2g"
    sandbox_cpus: str = "2"

    # UI -> API
    api_url: str = "http://127.0.0.1:8000"
    # allow key management from non-localhost clients (only for docker compose, where the UI
    # container is a different host); never enable on a machine reachable by others
    allow_remote_settings: bool = False

    @property
    def runs_dir(self) -> Path:
        return self.outputs_dir / "runs"

    @property
    def cache_dir(self) -> Path:
        return self.outputs_dir / "llm_cache"

    @property
    def tracking_uri(self) -> str:
        if self.mlflow_tracking_uri:
            return self.mlflow_tracking_uri
        return "sqlite:///" + (self.outputs_dir / "mlflow.db").as_posix()


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    return _settings


class AuditThresholds(BaseModel):
    """Numeric thresholds of the Methodology Auditor (see docs/PLAN.md, section 3)."""

    # target leakage: single-feature score
    leak_clf_critical: float = 0.97      # binary AUC / multiclass macro-F1
    leak_clf_high: float = 0.90
    leak_reg_critical: float = 0.95      # R^2
    leak_reg_high: float = 0.85
    leak_relative_to_full: float = 0.97  # "high" also needs single >= 97% of full model
    leak_max_features: int = 15          # features screened by MI before single-feature models
    # adversarial validation
    adv_medium: float = 0.80
    adv_high: float = 0.90
    # duplicates
    dup_cross_high: float = 0.01
    dup_cross_critical: float = 0.05
    dup_internal_medium: float = 0.05
    # preprocessing leakage (feature ~ full-data group target mean)
    prep_corr: float = 0.98
    # temporal / group split score drop (relative)
    split_drop_medium: float = 0.02
    split_drop_high: float = 0.05
    # class imbalance needing stratification
    imbalance_ratio: float = 0.25
    # fitting
    overfit_medium: float = 0.10
    overfit_high: float = 0.20
    weak_lift: float = 0.02


SEVERITY_WEIGHTS: dict[str, float] = {
    "none": 0.0,
    "low": 0.01,
    "medium": 0.03,
    "high": 0.08,
    "critical": 0.20,
}

# interactive: ask the user in the UI
# auto:        approve safe cleaning (dedupe), refuse to ship a model with unresolved critical findings
# auto_approve / auto_reject: answer every request the same way
HitlMode = Literal["interactive", "auto", "auto_approve", "auto_reject"]


class RunConfig(BaseModel):
    """Settings of one pipeline run (chosen in the UI or by the benchmark)."""

    seed: int = 42
    lam: float = Field(1.0, description="lambda in TAS = CV - lambda * total severity")
    max_iterations: int = 4
    min_improvement: float = 0.002
    n_trials: int = 12
    tune_timeout: int = 60          # seconds of Optuna search per candidate
    cv_folds: int = 5
    test_size: float = 0.2
    max_rows: int | None = 20000
    max_candidates: int = 3
    n_jobs: int = -1

    use_llm: bool = True
    use_auditor: bool = True
    use_replanning: bool = True
    hitl: HitlMode = "interactive"
    row_drop_approval: float = 0.20  # ask before dropping more than this fraction of rows

    explain: bool = True
    verify_code: bool = True
    track_mlflow: bool = True

    thresholds: AuditThresholds = Field(default_factory=AuditThresholds)
