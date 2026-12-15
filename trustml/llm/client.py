"""LLM router: Gemini (main) -> Groq -> OpenRouter, all via OpenAI-compatible endpoints.

Every call asks for a JSON object. Failures are loud:
- temporary errors (429 rate limit, 5xx, one timeout) are retried with backoff;
- permanent errors (bad key, unknown model) move on to the next configured provider,
  and every failed attempt is recorded in `last_call["attempts"]` so the UI can show it;
- if no provider produces valid JSON, `LLMError` is raised with each provider's reason.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trustml.config import Settings, get_settings
from trustml.errors import LLMError

log = logging.getLogger("trustml.llm")

PROVIDER_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}


class ProviderFailure(Exception):
    """One provider could not produce an answer (reason in the message, key redacted)."""


@dataclass
class Usage:
    calls: int = 0
    cached: int = 0
    failures: int = 0
    retries: int = 0
    failovers: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    by_provider: dict[str, int] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "cached": self.cached,
            "failures": self.failures,
            "retries": self.retries,
            "failovers": self.failovers,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "by_provider": dict(self.by_provider),
        }


class _DiskCache:
    def __init__(self, directory: Path):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self._path(key)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def set(self, key: str, value: dict) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(value), encoding="utf-8")
        tmp.replace(p)


def extract_json(text: str) -> dict | None:
    """Parse the first JSON object found in a model response."""
    if not text:
        return None
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        return obj if isinstance(obj, dict) else None
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def _short(exc: Exception, limit: int = 220) -> str:
    from trustml.settings_store import redact

    msg = str(exc).replace("\n", " ")
    return redact(msg)[:limit]


def _retry_after(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    try:
        value = resp.headers.get("retry-after") if resp is not None else None
        return min(60.0, float(value)) if value else None
    except (TypeError, ValueError):
        return None


class LLMClient:
    def __init__(self, settings: Settings | None = None, enabled: bool = True):
        self.settings = settings or get_settings()
        self.enabled = enabled and self.settings.llm_enabled
        self.usage = Usage()
        self.last_call: dict[str, Any] = {}
        self._cache = _DiskCache(self.settings.cache_dir) if self.settings.llm_cache else None
        self._clients: dict[str, Any] = {}
        self._no_json_mode: set[str] = set()

    # ------------------------------------------------------------------ providers
    def providers(self) -> list[tuple[str, str, str]]:
        """(name, api_key, model) for every configured provider, in LLM_PROVIDER_ORDER."""
        s = self.settings
        table = {
            "gemini": (s.gemini_api_key, s.gemini_model),
            "groq": (s.groq_api_key, s.groq_model),
            "openrouter": (s.openrouter_api_key, s.openrouter_model),
        }
        out = []
        for name in [p.strip() for p in s.llm_provider_order.split(",") if p.strip()]:
            key, model = table.get(name, (None, None))
            if key and model:
                out.append((name, key, model))
        return out

    @property
    def available(self) -> bool:
        return self.enabled and bool(self.providers())

    def _client(self, name: str, key: str):
        cache_key = (name, key)
        if cache_key not in self._clients:
            from openai import OpenAI

            self._clients[cache_key] = OpenAI(
                api_key=key,
                base_url=PROVIDER_URLS[name],
                timeout=self.settings.llm_timeout,
                max_retries=0,
            )
        return self._clients[cache_key]

    # ------------------------------------------------------------------ calls
    def complete_json(self, system: str, user: str, *, temperature: float = 0.2,
                      max_tokens: int | None = None) -> dict:
        max_tokens = max_tokens or self.settings.llm_max_tokens
        self.last_call = {"provider": None, "model": None, "cached": False, "attempts": []}
        if not self.available:
            reason = ("LLM use is switched off" if not self.enabled
                      else "no LLM provider has an API key (add one on the Settings page)")
            raise LLMError(f"Cannot call the LLM: {reason}.")

        key = hashlib.sha256(json.dumps([system, user, temperature, max_tokens]).encode()).hexdigest()
        if self._cache is not None:
            hit = self._cache.get(key)
            if hit is not None:
                parsed = extract_json(hit.get("content", ""))
                if parsed is not None:
                    with self.usage.lock:
                        self.usage.cached += 1
                    self.last_call.update(provider=hit.get("provider"), model=hit.get("model"), cached=True)
                    return parsed

        messages = [
            {"role": "system", "content": system + "\nRespond with a single JSON object only."},
            {"role": "user", "content": user},
        ]
        attempts = self.last_call["attempts"]
        for name, api_key, model in self.providers():
            try:
                content, finish = self.call_provider(name, api_key, model, messages, temperature, max_tokens)
            except ProviderFailure as exc:
                attempts.append({"provider": name, "model": model, "error": str(exc)})
                continue
            parsed = extract_json(content)
            if parsed is None:
                why = "answered with text that is not a JSON object"
                if finish == "length":
                    why += f" (output cut off at max_tokens={max_tokens}; raise LLM_MAX_TOKENS)"
                attempts.append({"provider": name, "model": model, "error": why})
                continue
            if attempts:
                with self.usage.lock:
                    self.usage.failovers += 1
            if self._cache is not None:
                self._cache.set(key, {"provider": name, "model": model, "content": content})
            self.last_call.update(provider=name, model=model)
            return parsed

        with self.usage.lock:
            self.usage.failures += 1
        detail = "; ".join(f"{a['provider']} ({a['model']}): {a['error']}" for a in attempts)
        raise LLMError(f"Every configured LLM provider failed. {detail}")

    def call_provider(self, name: str, api_key: str, model: str, messages: list[dict], temperature: float,
                      max_tokens: int) -> tuple[str, str | None]:
        """One provider, with retries for temporary errors. Returns (content, finish_reason)
        or raises ProviderFailure with the reason."""
        import openai

        client = self._client(name, api_key)
        attempt, timeouts = 0, 0
        while True:
            kwargs: dict[str, Any] = dict(model=model, messages=messages, temperature=temperature,
                                          max_tokens=max_tokens)
            if name not in self._no_json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = client.chat.completions.create(**kwargs)
                with self.usage.lock:
                    self.usage.calls += 1
                    self.usage.by_provider[name] = self.usage.by_provider.get(name, 0) + 1
                    if resp.usage:
                        self.usage.prompt_tokens += resp.usage.prompt_tokens or 0
                        self.usage.completion_tokens += resp.usage.completion_tokens or 0
                if not resp.choices:
                    raise ProviderFailure("returned no choices")
                choice = resp.choices[0]
                return choice.message.content or "", getattr(choice, "finish_reason", None)
            except openai.BadRequestError as exc:
                if "response_format" in kwargs and name not in self._no_json_mode:
                    # this provider/model lacks JSON mode; ask in plain text (the answer is still parsed as JSON)
                    log.info("%s rejected JSON mode, asking without it (%s)", name, _short(exc))
                    self._no_json_mode.add(name)
                    continue
                raise ProviderFailure(f"rejected the request: {_short(exc)}") from None
            except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                raise ProviderFailure(f"API key rejected: {_short(exc)}") from None
            except openai.NotFoundError as exc:
                raise ProviderFailure(f"model '{model}' not found: {_short(exc)}") from None
            except openai.RateLimitError as exc:
                reason = f"rate limited: {_short(exc)}"
                wait = _retry_after(exc) or min(30.0, 3.0 * 2 ** attempt)
            except openai.APITimeoutError:
                timeouts += 1
                reason = f"no answer within {self.settings.llm_timeout:.0f}s"
                if timeouts > 1:
                    raise ProviderFailure(f"{reason} (twice)") from None
                wait = 2.0
            except (openai.InternalServerError, openai.APIConnectionError) as exc:
                reason = f"server unavailable: {_short(exc)}"
                wait = _retry_after(exc) or min(30.0, 3.0 * 2 ** attempt)
            except ProviderFailure:
                raise
            except Exception as exc:  # noqa: BLE001 - reported, never swallowed
                raise ProviderFailure(f"{type(exc).__name__}: {_short(exc)}") from None
            attempt += 1
            if attempt > self.settings.llm_max_retries:
                raise ProviderFailure(f"{reason} (gave up after {attempt} attempts)")
            with self.usage.lock:
                self.usage.retries += 1
            log.warning("LLM %s/%s: %s; retry %d in %.0fs", name, model, reason, attempt, wait)
            time.sleep(wait)
