"""API-key handling: masking, validation (no .env injection), persistence, localhost-only access."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from trustml import settings_store
from trustml.config import get_settings

FAKE = "gsk_TESTKEY1234567890abcdWXYZ"


@pytest.fixture
def restore_settings():
    s = get_settings()
    saved = {a: getattr(s, a) for a in ("groq_api_key", "groq_model", "llm_provider_order")}
    yield
    for a, v in saved.items():
        setattr(s, a, v)


def test_env_file_update_preserves_other_lines(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# comment\nGEMINI_API_KEY=old\nSANDBOX=auto\n", encoding="utf-8")
    settings_store.update_env_file({"GEMINI_API_KEY": "newkey123", "GROQ_API_KEY": "gsk_x12345678"}, env)
    text = env.read_text(encoding="utf-8")
    assert "# comment" in text and "SANDBOX=auto" in text
    assert "GEMINI_API_KEY=newkey123" in text and "GEMINI_API_KEY=old" not in text
    assert "GROQ_API_KEY=gsk_x12345678" in text
    settings_store.update_env_file({"GEMINI_API_KEY": None}, env)
    assert "GEMINI_API_KEY" not in env.read_text(encoding="utf-8")


@pytest.mark.parametrize("bad", ["abc", "gsk_ok_but\nSANDBOX=docker", "has space 12345", 'quote"12345678'])
def test_invalid_keys_rejected(bad, restore_settings):
    with pytest.raises(settings_store.SettingsError):
        settings_store.apply_llm_update({"groq": {"api_key": bad}}, None, persist=False)
    assert get_settings().groq_api_key != bad


def test_view_never_contains_key(restore_settings):
    view = settings_store.apply_llm_update({"groq": {"api_key": FAKE}}, None, persist=False)
    assert FAKE not in str(view)
    assert view["providers"]["groq"] == {"configured": True, "key": "••••WXYZ", "model": get_settings().groq_model}
    assert settings_store.redact(f"error for key {FAKE}") == "error for key ••••WXYZ"


def test_api_is_localhost_only_and_masks(restore_settings):
    from api.main import app, local_only

    client = TestClient(app)  # TestClient's host is "testclient", i.e. not localhost
    assert client.get("/api/settings/llm").status_code == 403
    app.dependency_overrides[local_only] = lambda: None
    try:
        r = client.put("/api/settings/llm", json={"providers": {"groq": {"api_key": FAKE}}, "persist": False})
        assert r.status_code == 200 and FAKE not in r.text
        assert client.get("/api/settings/llm").json()["providers"]["groq"]["key"] == "••••WXYZ"
        bad = client.put("/api/settings/llm", json={"providers": {"groq": {"api_key": "x\nEVIL=1"}}, "persist": False})
        assert bad.status_code == 400
        assert FAKE not in client.get("/api/health").text
    finally:
        app.dependency_overrides.clear()
