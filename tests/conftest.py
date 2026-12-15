"""Test isolation:
- runs write to a temporary outputs folder, not the app's run history;
- the user's real API keys from .env are blanked (env vars override .env), so no test can
  ever call a real LLM provider or spend the user's quota.
"""
import os
import tempfile

os.environ.setdefault("OUTPUTS_DIR", tempfile.mkdtemp(prefix="trustml_test_outputs_"))
os.environ.setdefault("MLFLOW_ENABLED", "false")
for _key in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
    os.environ[_key] = ""
os.environ["SANDBOX"] = "subprocess"  # explicit: tests never need Docker
