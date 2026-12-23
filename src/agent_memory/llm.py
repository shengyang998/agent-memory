"""Pluggable zero-dependency LLM runner for semantic search, extract, and dream.

Supports:
  - `openai_compat`: OpenAI-compatible HTTP chat completions (Ollama, OpenAI, DeepSeek, etc.)
  - `cli`: local CLI subprocess receiving prompt on stdin and printing JSON on stdout

Open-source default: unconfigured (no outbound requests unless explicitly configured
in `~/.agents/config.json` or environment variables). Cloud-routed models (including
Ollama `:cloud` tags) require explicit `allow_cloud: true` and always redact secrets/PII.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from . import core, security

CLOUD_MODEL_TAG_RE = re.compile(r"(?:^|[:\-/])cloud(?:$|\b)", re.IGNORECASE)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


class LLMError(RuntimeError):
    """Raised when an LLM call fails or violates privacy/schema guards."""


def config_path() -> Path:
    raw = os.environ.get("AGENT_MEMORY_CONFIG", "").strip()
    if raw:
        return Path(raw).expanduser()
    return core.shared_home() / "config.json"


def load_config() -> dict[str, Any]:
    path = config_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def is_cloud_target(spec: dict[str, Any]) -> bool:
    """Return True if a runner sends prompts off-device (remote host or Ollama :cloud)."""
    provider = str(spec.get("provider") or "").lower()
    if provider == "cli":
        return bool(spec.get("is_cloud", True))
    base_url = str(spec.get("base_url") or "").strip()
    model = str(spec.get("model") or "").strip()
    if CLOUD_MODEL_TAG_RE.search(model):
        return True
    if not base_url:
        return True
    parsed = urllib.parse.urlparse(base_url)
    host = (parsed.hostname or "").lower()
    return host not in {"localhost", "127.0.0.1", "::1"}


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model output (plain JSON or fenced JSON block)."""
    text = raw_text.strip()
    if not text:
        raise LLMError("empty model response")

    candidates: list[str] = [text]
    for match in JSON_FENCE_RE.finditer(text):
        candidates.append(match.group(1).strip())

    # Fallback: outermost {...} span
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    raise LLMError("model output did not contain a valid JSON object")


def _number(name: str, value: Any) -> float | int:
    try:
        if isinstance(value, bool):
            raise ValueError
        if name in ("max_tokens", "max_retry_tokens"):
            n = int(value)
            if n <= 0 or (isinstance(value, float) and n != value):
                raise ValueError
            return n
        n = float(value)
        if not math.isfinite(n) or n < 0 or (name == "timeout_s" and n == 0):
            raise ValueError
        return n
    except (TypeError, ValueError, OverflowError):
        raise LLMError(f"invalid numeric value for {name}") from None


def _read_response(resp: Any, deadline: float) -> bytes:
    limit = 2 * 1024 * 1024
    data = bytearray()
    # HTTPResponse.read(n) may wait for multiple packets before returning.
    read = resp.read1 if isinstance(resp, http.client.HTTPResponse) else resp.read
    while time.monotonic() < deadline:
        one_shot = False
        try:
            chunk = read(min(64 * 1024, limit + 1 - len(data)))
        except TypeError:
            if time.monotonic() >= deadline:
                break
            # Some in-memory response adapters only expose read().
            chunk = resp.read()
            one_shot = True
        if time.monotonic() >= deadline:
            break
        if len(data) + len(chunk) > limit:
            raise LLMError("response exceeds 2 MiB")
        data.extend(chunk)
        if not chunk or one_shot:
            return bytes(data)
    raise LLMError("response deadline exceeded")


_HTTP_ERROR_TOKENS = frozenset({
    "invalid_request_error", "rate_limit_error", "server_error", "authentication_error",
    "permission_error", "not_found_error", "api_error", "overloaded_error",
    "context_length_exceeded", "insufficient_quota", "model_not_found", "invalid_api_key",
    "unsupported_parameter", "unsupported_value", "invalid_value", "billing_hard_limit_reached", "timeout",
})


def _http_status(exc: urllib.error.HTTPError, deadline: float) -> str:
    if time.monotonic() >= deadline:
        return ""
    try:
        obj = json.loads(exc.read(8192))
    except Exception:
        return ""
    error = obj.get("error") if isinstance(obj, dict) else None
    if not isinstance(error, dict):
        return ""
    return "".join(
        f" {key}={error[key]}" for key in ("type", "code")
        if isinstance(error.get(key), str) and error[key] in _HTTP_ERROR_TOKENS
    )


class LLMRunner:
    """Configured LLM runner with privacy redaction, timeouts, and strict JSON output."""

    def __init__(self, spec: dict[str, Any], *, allow_cloud: bool = False) -> None:
        self.spec = dict(spec)
        self.allow_cloud = (allow_cloud is True) or (
            os.environ.get("AGENT_MEMORY_ALLOW_CLOUD") == "1"
        )

    def _check_privacy_gate(self) -> None:
        if is_cloud_target(self.spec) and not self.allow_cloud:
            raise LLMError(
                "cloud-routed LLM target blocked because `allow_cloud` is not enabled "
                f"in {config_path()} (or AGENT_MEMORY_ALLOW_CLOUD=1)"
            )

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        redact: bool = True,
        timeout_s: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        self._check_privacy_gate()
        outbound_user = security.redact_for_llm(user_prompt) if redact else user_prompt
        provider = str(self.spec.get("provider") or "openai_compat").lower()
        effective_timeout = _number("timeout_s", self.spec.get("timeout_s", 60 if timeout_s is None else timeout_s))
        effective_max_tokens = _number("max_tokens", self.spec.get("max_tokens", 2048 if max_tokens is None else max_tokens))

        if provider == "openai_compat":
            raw = self._call_openai_compat(
                system_prompt,
                outbound_user,
                timeout_s=effective_timeout,
                max_tokens=effective_max_tokens,
            )
            return extract_json_object(raw)
        if provider == "cli":
            raw = self._call_cli(system_prompt, outbound_user, timeout_s=effective_timeout)
            return extract_json_object(raw)
        raise LLMError(f"unsupported LLM provider: {provider}")

    def _call_openai_compat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        timeout_s: float,
        max_tokens: int,
    ) -> str:
        base_url = str(self.spec.get("base_url") or "").rstrip("/")
        model = str(self.spec.get("model") or "").strip()
        if not base_url or not model:
            raise LLMError("openai_compat runner requires `base_url` and `model`")

        url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = str(self.spec.get("api_key") or "").strip()
        api_key_env = str(self.spec.get("api_key_env") or "").strip()
        if not api_key and api_key_env:
            api_key = os.environ.get(api_key_env, "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        token_param = self.spec.get("token_param", "max_tokens")
        if token_param not in ("max_tokens", "max_completion_tokens"):
            raise LLMError("invalid token_param")
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            token_param: max_tokens,
        }
        if self.spec.get("temperature", 0.0) is not None:
            payload["temperature"] = _number("temperature", self.spec.get("temperature", 0.0))
        retry_cap = _number("max_retry_tokens", self.spec.get("max_retry_tokens", 16384))
        if self.spec.get("reasoning_effort"):
            payload["reasoning_effort"] = str(self.spec["reasoning_effort"])
        if self.spec.get("response_format_json", True):
            payload["response_format"] = {"type": "json_object"}

        # When allow_cloud is False, bypass HTTP_PROXY/HTTPS_PROXY/system proxies so
        # localhost prompts cannot be silently routed off-machine.
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if not self.allow_cloud
            else urllib.request.build_opener()
        )
        deadline = time.monotonic() + timeout_s
        retry_length = self.spec.get("retry_on_length", True) is True
        step_down = {"max": "high", "xhigh": "high", "high": "medium", "medium": "low"}
        for attempt in range(1, 4):
            req = urllib.request.Request(
                url, data=json.dumps(payload, ensure_ascii=False).encode(), headers=headers, method="POST",
            )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LLMError(f"model={model} deadline exceeded before attempt={attempt}")
            try:
                with opener.open(req, timeout=remaining) as resp:
                    raw_bytes = _read_response(resp, deadline)
            except urllib.error.HTTPError as exc:
                with exc:
                    if exc.code in {400, 422} and "response_format" in payload and attempt < 3:
                        del payload["response_format"]
                        continue
                    status = _http_status(exc, deadline)
                raise LLMError(f"HTTP {exc.code} model={model} attempt={attempt}{status}") from None
            except LLMError:
                raise
            except Exception as exc:
                raise LLMError(f"transport error model={model}: {type(exc).__name__}") from None

            try:
                data = json.loads(raw_bytes)
                choice = data["choices"][0]
                message = choice.get("message") or {}
                reason = choice.get("finish_reason")
                content = message.get("content")
                if isinstance(content, list):
                    content = "\n".join(
                        str(part.get("text") or "") for part in content
                        if isinstance(part, dict) and part.get("type") in (None, "text", "output_text")
                    )
                if not isinstance(content, str):
                    content = ""
                reasoning_chars = len(message.get("reasoning") or message.get("reasoning_content") or "")
                usage = data.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                completion = usage.get("completion_tokens")
                reasoning = details.get("reasoning_tokens")
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                raise LLMError(f"malformed OpenAI-compatible response model={model}") from None

            refused = reason in ("refusal", "content_filter") or bool(message.get("refusal"))
            if not refused and reason != "length" and content.strip():
                return content
            if not refused and reason == "length" and retry_length and attempt < 3:
                limit = min(max_tokens * 2, retry_cap)
                effort = step_down.get(payload.get("reasoning_effort"))
                if limit > max_tokens or effort:
                    retry_length = False
                    max_tokens = max(limit, max_tokens)
                    payload[token_param] = max_tokens
                    if effort:
                        payload["reasoning_effort"] = effort
                    continue

            hint = ("refusal or content filter" if refused else
                    'raise max_tokens or set reasoning_effort="low"')
            if reason not in ("length", "stop", "refusal", "content_filter", "tool_calls", None):
                reason = "other"
            raise LLMError(
                f"model={model} finish_reason={reason} content_chars={len(content)} "
                f"reasoning_chars={reasoning_chars} completion_tokens={completion if isinstance(completion, int) else None} "
                f"reasoning_tokens={reasoning if isinstance(reasoning, int) else None} "
                f"max_tokens={max_tokens} attempt={attempt} – {hint}"
            )
        raise LLMError("request limit reached")

    def _call_cli(self, system_prompt: str, user_prompt: str, *, timeout_s: float) -> str:
        command = self.spec.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
            raise LLMError("cli runner requires `command` as a non-empty list of strings")
        combined_prompt = (
            f"{system_prompt.strip()}\n\n"
            "Return ONLY a single valid JSON object with no surrounding commentary.\n\n"
            f"{user_prompt.strip()}\n"
        )
        try:
            proc = subprocess.run(
                command,
                input=combined_prompt,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise LLMError(f"CLI runner timed out after {timeout_s}s") from exc
        except OSError as exc:
            raise LLMError(f"failed to execute CLI runner: {exc}") from exc
        if proc.returncode != 0:
            raise LLMError(f"CLI runner exited with code {proc.returncode}")
        return proc.stdout


def get_runner(role: str, config: dict[str, Any] | None = None) -> LLMRunner | None:
    """Resolve an LLMRunner for a role (`search`, `extract`, `dream`), or None if unconfigured."""
    cfg = config if config is not None else load_config()
    llm_cfg = cfg.get("llm") if isinstance(cfg.get("llm"), dict) else {}
    allow_cloud = llm_cfg.get("allow_cloud") is True

    role_spec = llm_cfg.get(role)
    if not isinstance(role_spec, dict):
        role_spec = llm_cfg.get("default")

    # Environment variable override for quick one-off runs.
    env_base = os.environ.get("AGENT_MEMORY_LLM_BASE_URL", "").strip()
    env_model = os.environ.get("AGENT_MEMORY_LLM_MODEL", "").strip()
    if not isinstance(role_spec, dict) and env_base and env_model:
        role_spec = {
            "provider": "openai_compat",
            "base_url": env_base,
            "model": env_model,
            "api_key_env": "AGENT_MEMORY_LLM_API_KEY",
        }

    if not isinstance(role_spec, dict) or not role_spec:
        return None
    if role_spec.get("enabled") is False:
        return None
    return LLMRunner(role_spec, allow_cloud=allow_cloud)
