"""Manage LLM provider settings at runtime (from the UI) without ever exposing keys.

- Keys are validated (no whitespace/quotes/newlines -> no .env injection).
- Reads return only masked keys.
- Optional persistence to the git-ignored `.env` file (atomic rewrite, other lines preserved).
"""
from __future__ import annotations

import re
import threading
from pathlib import Path

from trustml.config import ROOT, get_settings

PROVIDERS = {
    "gemini": ("GEMINI_API_KEY", "GEMINI_MODEL", "gemini_api_key", "gemini_model"),
    "groq": ("GROQ_API_KEY", "GROQ_MODEL", "groq_api_key", "groq_model"),
    "openrouter": ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "openrouter_api_key", "openrouter_model"),
}
KEY_RE = re.compile(r"^[A-Za-z0-9_\-.:]{8,300}$")
MODEL_RE = re.compile(r"^[A-Za-z0-9_\-.:/]{1,120}$")
ENV_PATH = ROOT / ".env"
_lock = threading.Lock()


class SettingsError(ValueError):
    pass


def mask(key: str | None) -> str | None:
    if not key:
        return None
    return "••••" + key[-4:] if len(key) > 8 else "••••"


def llm_view() -> dict:
    """Current provider configuration with masked keys (safe to send to a browser)."""
    s = get_settings()
    order = [p.strip() for p in s.llm_provider_order.split(",") if p.strip()]
    return {
        "order": order,
        "persisted_to_env": ENV_PATH.exists(),
        "providers": {
            name: {"configured": bool(getattr(s, kattr)), "key": mask(getattr(s, kattr)),
                   "model": getattr(s, mattr)}
            for name, (_, _, kattr, mattr) in PROVIDERS.items()
        },
    }


def update_env_file(updates: dict[str, str | None], path: Path = ENV_PATH) -> None:
    """Set (or remove, when the value is None) KEY=value lines, keeping everything else."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    out, seen = [], set()
    for line in lines:
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
        if m and m.group(1) in updates:
            k = m.group(1)
            seen.add(k)
            if updates[k] is not None:
                out.append(f"{k}={updates[k]}")
            continue
        out.append(line)
    for k, v in updates.items():
        if k not in seen and v is not None:
            out.append(f"{k}={v}")
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    tmp.replace(path)


def apply_llm_update(providers: dict[str, dict], order: list[str] | None, persist: bool) -> dict:
    """providers: {name: {"api_key": str | "" (remove) | None (keep), "model": str | None}}"""
    s = get_settings()
    env_updates: dict[str, str | None] = {}
    changes: list[tuple[str, object]] = []
    for name, upd in (providers or {}).items():
        if name not in PROVIDERS:
            raise SettingsError(f"Unknown provider '{name}'")
        env_key, env_model, kattr, mattr = PROVIDERS[name]
        key = upd.get("api_key")
        if key is not None:
            key = key.strip()
            if key == "":
                changes.append((kattr, None))
                env_updates[env_key] = None
            elif not KEY_RE.match(key):
                raise SettingsError(f"{name}: the API key has an unexpected format (letters, digits, - _ . : only).")
            else:
                changes.append((kattr, key))
                env_updates[env_key] = key
        model = upd.get("model")
        if model is not None:
            model = model.strip()
            if not MODEL_RE.match(model):
                raise SettingsError(f"{name}: invalid model name.")
            changes.append((mattr, model))
            env_updates[env_model] = model
    if order is not None:
        if not order or any(o not in PROVIDERS for o in order) or len(set(order)) != len(order):
            raise SettingsError("Provider order must list known providers without repeats.")
        changes.append(("llm_provider_order", ",".join(order)))
        env_updates["LLM_PROVIDER_ORDER"] = ",".join(order)
    with _lock:
        for attr, value in changes:      # validated everything first, then apply
            setattr(s, attr, value)
        if persist and env_updates:
            update_env_file(env_updates)
    return llm_view()


def redact(text: str) -> str:
    s = get_settings()
    for _, _, kattr, _ in PROVIDERS.values():
        k = getattr(s, kattr)
        if k:
            text = text.replace(k, mask(k) or "••••")
    return text


def test_providers() -> dict:
    """Send the kind of request the agents send (JSON mode, same token budget, same retries)
    to every configured provider and report whether valid JSON came back."""
    import time

    from trustml.llm.client import LLMClient, ProviderFailure, extract_json

    s = get_settings()
    client = LLMClient(enabled=True)
    messages = [{"role": "system", "content": "You are a test probe. Respond with a single JSON object only."},
                {"role": "user", "content": 'Return {"ok": true, "decision": "model works"}'}]
    out = {}
    for name, (_, _, kattr, mattr) in PROVIDERS.items():
        key, model = getattr(s, kattr), getattr(s, mattr)
        if not key:
            out[name] = {"ok": False, "configured": False, "model": model, "message": "no key"}
            continue
        t0 = time.time()
        try:
            content, finish = client.call_provider(name, key, model, messages, 0.0, s.llm_max_tokens)
            secs = time.time() - t0
            if extract_json(content) is not None:
                out[name] = {"ok": True, "configured": True, "model": model,
                             "message": f"valid JSON in {secs:.1f}s"}
            else:
                out[name] = {"ok": False, "configured": True, "model": model,
                             "message": f"answered in {secs:.1f}s but not with JSON (finish_reason={finish})"}
        except ProviderFailure as exc:
            out[name] = {"ok": False, "configured": True, "model": model, "message": redact(str(exc))[:400]}
    return out
