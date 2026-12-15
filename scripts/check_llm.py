"""Check which LLM providers configured in .env answer with valid JSON:

    .venv\\Scripts\\python.exe scripts\\check_llm.py

Same probe as the "Test configured providers" button on the Settings page. Keys are never printed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trustml.settings_store import test_providers  # noqa: E402

results = test_providers()
for name, r in results.items():
    state = "OK  " if r["ok"] else ("--  " if not r["configured"] else "FAIL")
    print(f"{state} {name:11s} {r.get('model', ''):40s} {r['message']}")
sys.exit(0 if any(r["ok"] for r in results.values()) else 1)
