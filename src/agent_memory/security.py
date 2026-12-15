"""Security scanning, wrapper-tag escaping, and outbound LLM redaction."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# Control characters excluding tab (\x09), LF (\x0a), and CR (\x0d).
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Zero-width, directional override/isolate, and BOM characters used in prompt hiding.
INVISIBLE_UNICODE_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]"
)

# XML-like framing tags used by harnesses to delimit trusted instructions or injected memory.
SPOOFED_TAG_RE = re.compile(
    r"</?(?:shared_agent_memory|global_agent_memory|system-reminder|"
    r"HOOK_INSTRUCTION|system_message|system-instruction)\b",
    re.IGNORECASE,
)

# Wrapper and framing tags neutralized by hook.py around injected memory blocks.
WRAPPER_TAG_RE = re.compile(
    r"<(/?(?:shared_agent_memory|global_agent_memory|system-reminder|"
    r"HOOK_INSTRUCTION|system_message|system-instruction)\b)",
    re.IGNORECASE,
)

PRIVATE_KEY_RE = re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")

# High-confidence credential patterns (ASCII boundaries so CJK-adjacent tokens still match).
_ASCII_BOUNDARY_L = r"(?<![A-Za-z0-9_-])"
_ASCII_BOUNDARY_R = r"(?![A-Za-z0-9_-])"
CREDENTIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("anthropic_key", re.compile(_ASCII_BOUNDARY_L + r"sk-ant-[A-Za-z0-9_-]{10,}" + _ASCII_BOUNDARY_R)),
    ("api_secret_key", re.compile(_ASCII_BOUNDARY_L + r"sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}" + _ASCII_BOUNDARY_R)),
    ("github_token", re.compile(_ASCII_BOUNDARY_L + r"gh[pousr]_[A-Za-z0-9]{20,}" + _ASCII_BOUNDARY_R)),
    ("github_pat", re.compile(_ASCII_BOUNDARY_L + r"github_pat_[A-Za-z0-9_]{20,}" + _ASCII_BOUNDARY_R)),
    ("aws_access_key", re.compile(_ASCII_BOUNDARY_L + r"AKIA[0-9A-Z]{16}" + _ASCII_BOUNDARY_R)),
    ("slack_token", re.compile(_ASCII_BOUNDARY_L + r"xox[baprs]-[A-Za-z0-9-]{10,}" + _ASCII_BOUNDARY_R)),
    ("resend_key", re.compile(_ASCII_BOUNDARY_L + r"re_[A-Za-z0-9_]{20,}" + _ASCII_BOUNDARY_R)),
    ("google_api_key", re.compile(_ASCII_BOUNDARY_L + r"AIza[0-9A-Za-z_-]{35}" + _ASCII_BOUNDARY_R)),
    ("bearer_token", re.compile(r"(?i)" + _ASCII_BOUNDARY_L + r"Bearer\s+[A-Za-z0-9._~+/=-]{24,}(?![A-Za-z0-9._~+/=-])")),
)

# Patterns for outbound redaction before sending transcript snippets to external LLMs.
EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?\d{3,4}[-.\s]?\d{4})(?!\d)")
HOME_PATH_RE = re.compile(r"(/(?:Users|home)/)([^/\s\"'`<>]+)")
INJECTED_BLOCK_RE = re.compile(
    r"<(shared_agent_memory|global_agent_memory)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)


def scan_text(text: str, field: str = "content") -> list[dict[str, str]]:
    """Scan text for high-confidence secrets, hidden chars, and spoofed tags.

    Never echoes matched secret values in returned findings.
    """
    if not text:
        return []
    findings: list[dict[str, str]] = []

    ctrl = CONTROL_CHAR_RE.search(text)
    if ctrl:
        findings.append(
            {
                "rule": "control_char",
                "field": field,
                "detail": f"contains ASCII control character U+{ord(ctrl.group(0)):04X}",
            }
        )

    inv = INVISIBLE_UNICODE_RE.search(text)
    if inv:
        findings.append(
            {
                "rule": "invisible_unicode",
                "field": field,
                "detail": f"contains hidden/bidi Unicode character U+{ord(inv.group(0)):04X}",
            }
        )

    tag = SPOOFED_TAG_RE.search(text)
    if tag:
        findings.append(
            {
                "rule": "spoofed_tag",
                "field": field,
                "detail": f"contains reserved framing tag `{tag.group(0)}>`",
            }
        )

    if PRIVATE_KEY_RE.search(text):
        findings.append(
            {
                "rule": "private_key",
                "field": field,
                "detail": "contains PEM private key block",
            }
        )

    for label, pattern in CREDENTIAL_PATTERNS:
        if pattern.search(text):
            findings.append(
                {
                    "rule": "credential",
                    "field": field,
                    "detail": f"matches high-confidence credential pattern ({label})",
                }
            )
            break

    return findings


def validate_write_fields(fields: dict[str, str | None]) -> list[dict[str, str]]:
    """Validate all text fields before persisting a memory topic or index line."""
    findings: list[dict[str, str]] = []
    for field_name, value in fields.items():
        if value:
            findings.extend(scan_text(value, field=field_name))
    return findings


def scan_store(mdir: Path, *, include_cold: bool = False) -> list[dict[str, Any]]:
    """Read-only security scan across catalogs and topic files in a memory directory."""
    if not mdir.is_dir():
        return []
    patterns = ["*.md", "*.md.off"] if include_cold else ["*.md"]
    paths: list[Path] = []
    for pat in patterns:
        paths.extend(mdir.rglob(pat))

    issues: list[dict[str, Any]] = []
    for path in sorted(set(paths)):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            rel = str(path.relative_to(mdir))
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_findings = scan_text(text, field="file")
        if file_findings:
            issues.append(
                {
                    "file": rel,
                    "findings": file_findings,
                }
            )
    return issues


def escape_wrapper_tags(text: str) -> str:
    """Neutralize wrapper tags so injected memory cannot break out of hook framing."""
    return WRAPPER_TAG_RE.sub(r"&lt;\1", text)


def strip_injected_memory_blocks(text: str) -> str:
    """Remove injected shared/global memory blocks from transcripts to prevent echo loops."""
    return INJECTED_BLOCK_RE.sub("[injected-memory-omitted]", text)


def redact_for_llm(text: str) -> str:
    """Redact secrets, PII, local usernames, and injected memory blocks before LLM calls."""
    out = strip_injected_memory_blocks(text)
    out = re.sub(
        r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
        r"(?:[\s\S]*?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|"
        r"[\s\S]*\Z)",
        "[REDACTED_PRIVATE_KEY]",
        out,
    )
    out = PRIVATE_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", out)
    for label, pattern in CREDENTIAL_PATTERNS:
        out = pattern.sub(f"[REDACTED_{label.upper()}]", out)
    out = EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    out = PHONE_RE.sub("[REDACTED_PHONE]", out)
    out = HOME_PATH_RE.sub(r"\1<user>", out)
    out = CONTROL_CHAR_RE.sub("", out)
    out = INVISIBLE_UNICODE_RE.sub("", out)
    return out
