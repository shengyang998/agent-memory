"""Security scanning, wrapper-tag escaping, and outbound LLM redaction."""

from __future__ import annotations

import re
from collections.abc import Iterator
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
    r"</?(?:shared_agent_memory|global_agent_memory|agent_session_transcript|recent_agent_sessions|system-reminder|"
    r"HOOK_INSTRUCTION|system_message|system-instruction)\b",
    re.IGNORECASE,
)

# Wrapper and framing tags neutralized by hook.py around injected memory blocks.
WRAPPER_TAG_RE = re.compile(
    r"<(/?(?:shared_agent_memory|global_agent_memory|agent_session_transcript|recent_agent_sessions|system-reminder|"
    r"HOOK_INSTRUCTION|system_message|system-instruction)\b)",
    re.IGNORECASE,
)

PRIVATE_KEY_RE = re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY(?: BLOCK)?-----")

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
_INJECTED_TAG = re.compile(
    r"<(/?)(shared_agent_memory|global_agent_memory|agent_session_transcript|recent_agent_sessions)\b[^<>]*>",
    re.IGNORECASE,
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
            if find_redaction_placeholders(value):
                findings.append({"field": field_name, "rule": "redaction_placeholder",
                                 "detail": "contains an unresolved redaction placeholder"})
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


def paired_blocks(text: str, pattern: re.Pattern[str]) -> Iterator[tuple[str, int, int]]:
    """Yield outer paired headers and end offsets in opening order, even with orphan tags."""
    stacks: dict[str, list[int]] = {}
    pairs: dict[int, tuple[re.Match, int]] = {}
    for tag in pattern.finditer(text):
        stack = stacks.setdefault(tag[2].lower(), [])
        if not tag[1]:
            stack.append(tag.start())
            pairs[tag.start()] = (tag, 0)
        elif stack:
            start = stack.pop()
            pairs[start] = (pairs[start][0], tag.end())
    end = 0
    for header, stop in pairs.values():
        if stop and header.start() >= end:
            yield header.group(), header.start(), stop
            end = stop


def injected_blocks(text: str) -> Iterator[tuple[str, int, int]]:
    return paired_blocks(text, _INJECTED_TAG)


def strip_paired_blocks(text: str, pattern: re.Pattern[str], replacement: str = "") -> str:
    parts = []
    start = 0
    for _, left, right in paired_blocks(text, pattern):
        parts.extend((text[start:left], replacement))
        start = right
    parts.append(text[start:])
    return "".join(parts)


def strip_injected_memory_blocks(text: str) -> str:
    """Remove paired memory blocks in linear time without joining neighboring words."""
    return strip_paired_blocks(text, _INJECTED_TAG, "[injected-memory-omitted]")


def redact_secrets(text: str) -> str:
    """Remove secrets and framing while retaining local contact and path context."""
    out = strip_injected_memory_blocks(INVISIBLE_UNICODE_RE.sub("", CONTROL_CHAR_RE.sub("", text)))
    out = re.sub(
        r"-----BEGIN ((?:[A-Z0-9 ]+ )?PRIVATE KEY(?: BLOCK)?)-----.*?(?:-----END \1-----|\Z)",
        "[REDACTED_PRIVATE_KEY]", out, flags=re.DOTALL,
    )
    for label, pattern in CREDENTIAL_PATTERNS:
        out = pattern.sub(f"[REDACTED_{label.upper()}]", out)
    return out


def sanitize_transcript_for_display(text: str) -> str:
    return escape_wrapper_tags(redact_secrets(text))


def redact_for_llm(text: str) -> str:
    out = EMAIL_RE.sub("[REDACTED_EMAIL]", redact_secrets(text))
    out = PHONE_RE.sub("[REDACTED_PHONE]", out)
    return escape_wrapper_tags(HOME_PATH_RE.sub(r"\1<user>", out))


# Consume URLs intact, including query parameters that contain a home token.
_HOME_TOKEN = re.compile(
    r"""\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s"'\x60<>]*(?:<user>[^\s"'\x60<>]*)*"""
    r"""|(?<![:/\w])/(Users|home)/<user>(?=$|[/\s"'\x60<>.,;:!?)])"""
)


def restore_home_paths(text: str, home: Path | None = None) -> str:
    target = str(home or Path.home())
    prefix = next((part for part in ("Users", "home") if target.startswith(f"/{part}/")), None)
    return _HOME_TOKEN.sub(lambda m: target if m[1] and prefix in (None, m[1]) else m[0], text)


def find_redaction_placeholders(text: str) -> list[str]:
    return re.findall(r"\[REDACTED_[A-Z0-9_]+\]|/(?:Users|home)/<user>", text)


_LITERAL = re.compile(
    r"https?://[^\s\x60]+|(?<!\w)~?/[^\s\x60]+|--[\w-]+|"
    r"[vV]\d+(?:\.\d+)*|\d+(?:\.\d+)+|\d{4}-\d{2}-\d{2}|(?<!\w)\d+(?!\w)|\d{2,}|\x60[^\x60\n]+\x60"
)
_LIST_MARKER = re.compile(r"(?m)^[^\S\n]*\d+\.\s+")


def missing_literals(text: str, evidence: str) -> list[str]:
    """Check whole numeric values and exact paths, flags, URLs and inline commands."""
    missing = []
    evidence = _LIST_MARKER.sub("", evidence)
    for match in _LITERAL.finditer(_LIST_MARKER.sub("", text)):
        value = match.group().rstrip(".,;:!?)。").strip("\x60")
        # A longer version, flag or path must not validate a shorter literal.
        if not value:
            continue
        boundary = r"(?![\w/-]|\.\w)" if value.startswith(("/", "~/", "--", "http")) else r"(?!\w|\.\d)"
        if not re.search(r"(?<![\w.])" + re.escape(value) + boundary, evidence):
            missing.append(value)
    return list(dict.fromkeys(missing))
