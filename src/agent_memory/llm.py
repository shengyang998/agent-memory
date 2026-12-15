"""Pluggable zero-dependency LLM runner for semantic search, extract, and dream.

Supports:
  - `openai_compat`: OpenAI-compatible HTTP chat completions (Ollama, OpenAI, DeepSeek, etc.)
  - `cli`: local CLI subprocess receiving prompt on stdin and printing JSON on stdout

Open-source default: unconfigured (no outbound requests unless explicitly configured
in `~/.agents/config.json` or environment variables). Cloud-routed models (including
Ollama `:cloud` tags) require explicit `allow_cloud: true` and always redact secrets/PII.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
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
        effective_timeout = float(
            self.spec.get("timeout_s") or timeout_s or 60
        )
        effective_max_tokens = int(
            self.spec.get("max_tokens") or max_tokens or 2048
        )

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

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(self.spec.get("temperature", 0.0)),
            "max_tokens": max_tokens,
        }
        if self.spec.get("reasoning_effort"):
            payload["reasoning_effort"] = str(self.spec["reasoning_effort"])
        if self.spec.get("response_format_json", True):
            payload["response_format"] = {"type": "json_object"}

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        # When allow_cloud is False, bypass HTTP_PROXY/HTTPS_PROXY/system proxies so
        # localhost prompts cannot be silently routed off-machine.
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if not self.allow_cloud
            else urllib.request.build_opener()
        )
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            # Retry once without response_format if server rejects json_object parameter.
            if exc.code in {400, 422} and "response_format" in payload:
                payload.pop("response_format", None)
                req2 = urllib.request.Request(
                    url,
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                try:
                    with opener.open(req2, timeout=timeout_s) as resp2:
                        raw_bytes = resp2.read()
                except Exception as exc2:
                    raise LLMError(f"HTTP error calling {url}: {exc2}") from exc2
            else:
                raise LLMError(f"HTTP {exc.code} calling {url}") from exc
        except Exception as exc:
            raise LLMError(f"transport error calling {url}: {exc}") from exc

        try:
            data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            choices = data.get("choices") or []
            message = choices[0].get("message") or {}
            content = message.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    str(part.get("text") or "") for part in content if isinstance(part, dict)
                )
            if not isinstance(content, str) or not content.strip():
                raise LLMError("empty assistant message content")
            return content
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(f"malformed OpenAI-compatible response: {exc}") from exc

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
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise LLMError(f"CLI runner timed out after {timeout_s}s") from exc
        except OSError as exc:
            raise LLMError(f"failed to execute CLI runner: {exc}") from exc
        if proc.returncode != 0:
            stderr_tail = (proc.stderr or "").strip()[-300:]
            raise LLMError(f"CLI runner exited with code {proc.returncode}: {stderr_tail}")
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
