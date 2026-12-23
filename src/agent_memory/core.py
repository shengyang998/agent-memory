"""Resolve and maintain the shared agent memory store.

The canonical store is Claude Code's auto-memory directory for the current
project. Claude Code and the opencode-claude-memory plugin write it natively;
Codex, omp, kiro-cli, and agy share the same files via SessionStart hooks,
the stdio MCP server, and the shared protocol in AGENTS.md.

Path resolution mirrors the installed opencode-claude-memory plugin, which
mirrors Claude Code: walk up to the git root, resolve linked worktrees back to
the main checkout, then sanitize the canonical root with Claude's djb2 scheme.

Usage:
    agent-memory [--root PATH] path
    agent-memory [--root PATH] index
    agent-memory [--root PATH] digest
    agent-memory [--root PATH] show FILE
    agent-memory [--root PATH] check
    agent-memory [--root PATH] sync
    agent-memory [--root PATH] save --file NAME --name SLUG \
        --description TEXT --type TYPE [--title TITLE] [--source TEXT] \
        [--content TEXT]
    agent-memory [--root PATH] compact [--write]
    agent-memory [--root PATH] cold [--write]
    agent-memory [--root PATH] dream [--days N] [--limit N]
    agent-memory [--root PATH] status [--json]
    agent-memory install [--harness NAME...] [--dry-run] [--no-mcp]
    agent-memory uninstall [--harness NAME...] [--dry-run]
    agent-memory [--root PATH] hook {codex,agy,kiro,omp,raw} [--json]
    agent-memory [--root PATH] mcp
"""

from __future__ import annotations

import copy
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from . import security

try:
    import yaml
except ImportError:  # pragma: no cover - macOS system Python ships PyYAML
    yaml = None

ENTRYPOINT_LINES = 200
ENTRYPOINT_UNITS = 25_000
COMPACT_TARGET_UNITS = 20_000
GLOBAL_ENTRYPOINT_LINES = 40
GLOBAL_ENTRYPOINT_UNITS = 4_000
COMPACT_HOOK_CHARS = 90
SOURCE_MAX_CHARS = 500
MAX_MEMORY_FILES = 200
DIGEST_LINES = 200
DIGEST_UNITS = 25_000
MAX_SANITIZED_LENGTH = 200
MAX_HOOK_CHARS = 200
FRONTMATTER_MAX_LINES = 30
SECTION_BY_KIND = {
    "user": "## User",
    "feedback": "## Feedback",
    "project": "## Project",
    "reference": "## Reference",
}
CANONICAL_SECTION_ORDER = ("## User", "## Feedback", "## Project", "## Reference")
JS_WS = "\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
JS_WS_START = re.compile("^[" + JS_WS + "]+")
JS_WS_END = re.compile("[" + JS_WS + "]+$")
JS_WS_ANY = re.compile("[" + JS_WS + "]")
LOSSY_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}\.\d{7,}")

def shared_home() -> Path:
    raw = os.environ.get("AGENT_MEMORY_HOME", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".agents"


def lock_file() -> Path:
    return shared_home() / ".agent-memory.lock"

POINTER_RE = re.compile(
    r"^\s*[-*]\s+\[(.*?)\]\(([^)\s]+)\)(?:\s+[—–-]\s+(.*))?$"
)
NATIVE_POINTER_RE = re.compile(r"^\s*[-*]\s+\[.*?\]\(([^()\s]+)\)")
HEADING_RE = re.compile(r"^##\s+(.*\S)\s*$")
BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"


# ---------------------------------------------------------------- paths


def nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value)


def utf16_units(value: str) -> int:
    return len(value.encode("utf-16-le", "surrogatepass")) // 2


def simple_hash(value: str) -> str:
    """Claude Code's djb2 hash, rendered in base36."""
    data = value.encode("utf-16-le", "surrogatepass")
    h = 0
    for i in range(0, len(data), 2):
        code_unit = data[i] | (data[i + 1] << 8)
        h = ((h << 5) - h + code_unit) & 0xFFFFFFFF
    if h >= 0x80000000:
        h -= 0x100000000
    number = abs(h)
    if number == 0:
        return "0"
    out = []
    while number:
        number, rem = divmod(number, 36)
        out.append(BASE36[rem])
    return "".join(reversed(out))


def truncate_units(value: str, limit: int) -> str:
    raw = value.encode("utf-16-le", "surrogatepass")
    if len(raw) <= limit * 2:
        return value
    return raw[: limit * 2].decode("utf-16-le", "surrogatepass")


def sanitize_path(value: str) -> str:
    """Claude Code / opencode-claude-memory sanitizePath().

    The plugin sanitizes the string as given (git roots are normalized to NFC
    before this call; non-git paths are not), so do not normalize here.
    """
    units = value.encode("utf-16-le", "surrogatepass")
    chars: list[str] = []
    for i in range(0, len(units), 2):
        code_unit = units[i] | (units[i + 1] << 8)
        char = chr(code_unit)
        chars.append(char if char.isascii() and char.isalnum() else "-")
    sanitized = "".join(chars)
    if utf16_units(sanitized) <= MAX_SANITIZED_LENGTH:
        return sanitized
    return f"{truncate_units(sanitized, MAX_SANITIZED_LENGTH)}-{simple_hash(value)}"


def claude_config_dir() -> Path:
    raw = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    path = Path(raw).expanduser() if raw else Path.home() / ".claude"
    return Path(nfc(os.path.abspath(path)))


def find_git_root(start: str) -> str | None:
    current = nfc(os.path.abspath(start))
    while True:
        git_path = os.path.join(current, ".git")
        if os.path.isdir(git_path) or os.path.isfile(git_path):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def resolve_canonical_root(git_root: str) -> str:
    """Resolve a linked worktree back to the main checkout, like the plugin."""
    git_path = os.path.join(git_root, ".git")
    if not os.path.isfile(git_path):
        return nfc(git_root)
    try:
        content = Path(git_path).read_text(encoding="utf-8").strip()
        if not content.startswith("gitdir:"):
            return nfc(git_root)
        worktree_git_dir = os.path.abspath(
            os.path.join(git_root, content[len("gitdir:") :].strip())
        )
        common_raw = Path(worktree_git_dir, "commondir").read_text(encoding="utf-8").strip()
        common_dir = os.path.abspath(os.path.join(worktree_git_dir, common_raw))
        if os.path.dirname(worktree_git_dir) != os.path.join(common_dir, "worktrees"):
            return nfc(git_root)
        backlink = os.path.realpath(
            Path(worktree_git_dir, "gitdir").read_text(encoding="utf-8").strip()
        )
        expected = os.path.join(os.path.realpath(git_root), ".git")
        if backlink != expected:
            return nfc(git_root)
        if common_dir.endswith(os.sep + ".git") or common_dir.endswith("/.git"):
            return nfc(os.path.dirname(common_dir))
        return nfc(common_dir)
    except (OSError, ValueError):
        return nfc(git_root)


def project_root(explicit: str | None) -> Path:
    start = Path(explicit).expanduser() if explicit else Path.cwd()
    start = Path(os.path.abspath(start))
    if not start.is_dir():
        raise SystemExit(f"not a directory: {start}")
    git_root = find_git_root(str(start))
    if git_root:
        return Path(resolve_canonical_root(git_root))
    return start


def expected_memory_dir(root: Path) -> Path:
    return claude_config_dir() / "projects" / sanitize_path(str(root)) / "memory"


def global_memory_dir() -> Path:
    return shared_home() / "global-memory"


def resolve_store_dir(root: Path, scope: str = "project") -> Path:
    if scope == "global":
        return global_memory_dir()
    if scope == "project":
        return expected_memory_dir(root)
    raise ValueError(f"unsupported memory scope: {scope}")


def guard_overrides(root: Path) -> None:
    """Refuse configurations the shared file-level protocol cannot mirror."""
    if os.environ.get("CLAUDE_CODE_PROJECT_DIR_NAME", "").strip():
        raise SystemExit(
            "CLAUDE_CODE_PROJECT_DIR_NAME is set; Claude Code would use a project "
            "directory the OpenCode memory plugin cannot resolve. Unset it or keep "
            "the shared store disabled."
        )

    expected = expected_memory_dir(root)
    settings = [
        claude_config_dir() / "settings.json",
        claude_config_dir() / "settings.local.json",
        root / ".claude" / "settings.json",
        root / ".claude" / "settings.local.json",
    ]
    for path in settings:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        configured = data.get("autoMemoryDirectory")
        if not configured:
            continue
        target = Path(str(configured)).expanduser()
        try:
            target = target.resolve()
        except OSError:
            target = Path(os.path.abspath(target))
        if target != expected.resolve():
            raise SystemExit(
                f"autoMemoryDirectory in {path} points at {target}, but the shared "
                f"store is {expected}. The OpenCode plugin ignores autoMemoryDirectory; "
                "remove it or point it at the shared directory."
            )


# ------------------------------------------------------------- snapshots


def read_catalog(mdir: Path, name: str) -> str:
    """Read a catalog as a regular file inside the store; empty when absent."""
    path = resolve_inside(mdir, name)
    if path is None:
        raise ValueError(f"{name} resolves outside the memory directory")
    if path.is_symlink():
        raise ValueError(f"{name} is a symlink; catalogs must be regular files")
    if not path.is_file():
        return ""
    return path.read_bytes().decode("utf-8")


def read_catalogs(mdir: Path) -> tuple[str, str]:
    return read_catalog(mdir, "MEMORY.md"), read_catalog(mdir, "MEMORY-archive.md")


def catalog_records(text: str) -> tuple[list[str], list[str]]:
    records = text.split("\n")
    if records and records[-1] == "":
        records.pop()
    cleaned: list[str] = []
    errors: list[str] = []
    for record in records:
        if "\u2028" in record or "\u2029" in record:
            errors.append(record[:200])
        if record.endswith("\r"):
            record = record[:-1]
        if "\r" in record:
            errors.append(record[:200])
        cleaned.append(record)
    return cleaned, errors


def read_index_dir(mdir: Path) -> tuple[bytes | None, str | None, str | None]:
    path = mdir / "MEMORY.md"
    if path.is_symlink():
        return None, None, f"MEMORY.md is a symlink; catalogs must be regular files: {path}"
    if resolve_inside(mdir, "MEMORY.md") is None:
        return None, None, f"MEMORY.md resolves outside the memory directory: {path}"
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None, None, f"MEMORY.md not found: {path}"
    except OSError as exc:
        return None, None, f"cannot read {path}: {exc}"
    try:
        return data, data.decode("utf-8"), None
    except UnicodeDecodeError as exc:
        return data, None, f"invalid UTF-8 in {path}: {exc}"


def read_index(root: Path, scope: str = "project") -> tuple[bytes | None, str | None, str | None]:
    return read_index_dir(resolve_store_dir(root, scope))


def parse_pointer(line: str) -> dict | None:
    match = POINTER_RE.match(line)
    if not match:
        return None
    return {
        "title": match.group(1).strip(),
        "target": match.group(2).strip(),
        "hook": (match.group(3) or "").strip(),
        "raw": line.rstrip(),
    }


def target_path(mdir: Path, target: str) -> Path:
    if os.path.isabs(target):
        return Path(target)
    return mdir / target


def resolve_inside(mdir: Path, target: str) -> Path | None:
    """Lexical and symlink containment, mirroring the plugin's checks."""
    root = Path(os.path.abspath(mdir))
    candidate = Path(os.path.abspath(target_path(root, target)))
    if candidate != root and not str(candidate).startswith(str(root) + os.sep):
        return None
    real_root = Path(os.path.realpath(root))
    probe = candidate
    while probe != root and not os.path.lexists(probe):
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    real_probe = Path(os.path.realpath(probe))
    if real_probe != real_root and not str(real_probe).startswith(str(real_root) + os.sep):
        return None
    return candidate


def topic_type(mdir: Path, target: str) -> str | None:
    path = resolve_inside(mdir, target)
    if path is None or not path.is_file():
        return None
    try:
        text = read_topic(path)
    except (OSError, UnicodeDecodeError):
        return None
    parts = split_frontmatter(text)
    if parts is None:
        return None
    front = parts[0]
    kind = native_fields(front).get("type")
    return kind.lower() if kind else None


def split_frontmatter(text: str) -> tuple[str, str] | None:
    """Match the native reader: JS-style trim, LF-only split, exact closing line."""
    stripped = JS_WS_START.sub("", text)
    lines = stripped.split("\n")
    if not lines or not lines[0].startswith("---"):
        return None
    for index in range(1, min(len(lines), FRONTMATTER_MAX_LINES)):
        if JS_WS_END.sub("", lines[index]) == "---":
            return "\n".join(lines[1:index]), "\n".join(lines[index + 1 :])
    return None


def fenced_header_ok(front: str) -> bool:
    return len(("---\n" + front + "\n---").split("\n")) <= FRONTMATTER_MAX_LINES


def has_merge_keys(node) -> bool:
    if yaml is None:
        return False
    if isinstance(node, yaml.nodes.MappingNode):
        for key_node, value_node in node.value:
            if key_node.value == "<<":
                return True
            if has_merge_keys(value_node):
                return True
    elif isinstance(node, yaml.nodes.SequenceNode):
        return any(has_merge_keys(child) for child in node.value)
    return False


def has_lossy_timestamps(node) -> bool:
    if yaml is None:
        return False
    if isinstance(node, yaml.nodes.ScalarNode):
        return (
            node.tag == "tag:yaml.org,2002:timestamp"
            and re.search(r"\.\d{7,}", node.value) is not None
        )
    if isinstance(node, yaml.nodes.MappingNode):
        return any(
            has_lossy_timestamps(k) or has_lossy_timestamps(v)
            for k, v in node.value
        )
    if isinstance(node, yaml.nodes.SequenceNode):
        return any(has_lossy_timestamps(child) for child in node.value)
    return False


def has_colliding_keys(node) -> bool:
    """Detect distinct YAML keys that collapse to one Python value (`1` vs `true`)."""
    if yaml is None:
        return False
    if isinstance(node, yaml.nodes.MappingNode):
        seen: list[tuple] = []
        for key_node, value_node in node.value:
            try:
                key_value = yaml.safe_load(yaml.serialize(key_node))
            except Exception:
                key_value = ("raw", key_node.value)
            for previous in seen:
                if key_value == previous[0] and type(key_value) is not type(previous[0]):
                    return True
            seen.append((key_value, key_node))
            if has_colliding_keys(value_node):
                return True
    elif isinstance(node, yaml.nodes.SequenceNode):
        return any(has_colliding_keys(child) for child in node.value)
    return False


def trim_js(value: str) -> str:
    return JS_WS_END.sub("", JS_WS_START.sub("", value))


def read_topic(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def looks_like_header(text: str) -> bool:
    return JS_WS_START.sub("", text).startswith("---")


def _stringify_date_or_str(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    return None


def _parse_aliases_value(value: Any) -> list[str]:
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, str):
                cleaned = " ".join(item.split())
                if cleaned:
                    out.append(cleaned)
        return out
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return []


def frontmatter_meta(path: Path) -> dict[str, Any]:
    """Parse structured frontmatter metadata, preserving YAML dates, nested fields, aliases, and pinning."""
    try:
        text = read_topic(path)
    except (OSError, UnicodeDecodeError):
        return {}
    parts = split_frontmatter(text)
    if parts is None:
        return {}
    front = parts[0]
    if yaml is not None:
        try:
            data = yaml.safe_load(front)
        except Exception:
            data = None
        if isinstance(data, dict):
            meta: dict[str, Any] = {}
            for key in ("name", "description", "source", "absorbed_into", "superseded_by"):
                value = data.get(key)
                if isinstance(value, str):
                    meta[key] = value
            mod = _stringify_date_or_str(data.get("modified"))
            if mod:
                meta["modified"] = mod
            if isinstance(data.get("pinned"), bool):
                meta["pinned"] = data["pinned"]
            aliases = _parse_aliases_value(data.get("aliases"))
            if aliases:
                meta["aliases"] = aliases
            if isinstance(data.get("originSessionId"), str) and data["originSessionId"].strip():
                meta["originSessionId"] = data["originSessionId"].strip()
            if isinstance(data.get("origin"), str) and data["origin"].strip():
                meta["origin"] = data["origin"].strip()
            metadata = data.get("metadata")
            if isinstance(metadata, dict):
                if isinstance(metadata.get("type"), str):
                    meta["type"] = metadata["type"]
                m_mod = _stringify_date_or_str(metadata.get("modified"))
                if m_mod:
                    meta["modified"] = m_mod
                if isinstance(metadata.get("originSessionId"), str) and metadata["originSessionId"].strip():
                    meta["originSessionId"] = metadata["originSessionId"].strip()
                if isinstance(metadata.get("origin"), str) and metadata["origin"].strip():
                    meta["origin"] = metadata["origin"].strip()
                if "pinned" not in meta and isinstance(metadata.get("pinned"), bool):
                    meta["pinned"] = metadata["pinned"]
                if "absorbed_into" not in meta and isinstance(metadata.get("absorbed_into"), str):
                    meta["absorbed_into"] = metadata["absorbed_into"]
                if "superseded_by" not in meta and isinstance(metadata.get("superseded_by"), str):
                    meta["superseded_by"] = metadata["superseded_by"]
                if "aliases" not in meta:
                    m_aliases = _parse_aliases_value(metadata.get("aliases"))
                    if m_aliases:
                        meta["aliases"] = m_aliases
            if "type" not in meta and isinstance(data.get("type"), str):
                meta["type"] = data["type"]
            return meta

    meta = {}
    for line in front.split("\n"):
        match = re.match(r"^([A-Za-z_-]+):\s*(.*)$", line)
        if match:
            k, v = match.group(1), match.group(2).strip().strip("'\"")
            if k == "pinned":
                if v.lower() == "true":
                    meta["pinned"] = True
                elif v.lower() == "false":
                    meta["pinned"] = False
            elif k == "aliases":
                parsed = _parse_aliases_value(v)
                if parsed:
                    meta["aliases"] = parsed
            elif v:
                meta[k] = v
        nested = re.match(r"^[ \t]+([A-Za-z_-]+):\s*(.+?)\s*$", line)
        if nested:
            nk, nv = nested.group(1), nested.group(2).strip().strip("'\"")
            if nk in {"type", "modified", "originSessionId", "origin", "absorbed_into", "superseded_by"} and nv:
                meta[nk] = nv
    return meta


def frontmatter_fields(path: Path) -> dict[str, str]:
    meta = frontmatter_meta(path)
    out: dict[str, str] = {}
    for key in ("name", "description", "source", "modified", "type", "originSessionId", "absorbed_into", "superseded_by"):
        val = meta.get(key)
        if isinstance(val, str):
            out[key] = val
    return out


def has_valid_hub(mdir: Path, meta: dict[str, Any]) -> bool:
    hub = meta.get("absorbed_into")
    if not isinstance(hub, str) or not hub.strip():
        return False
    hub_name = os.path.normpath(hub.strip())
    if not valid_memory_name(hub_name):
        return False
    hub_path = resolve_inside(mdir, hub_name)
    return hub_path is not None and hub_path.is_file()


def is_pinned(mdir: Path, target: str) -> bool:
    """Decide whether a topic is pinned to startup injection.

    Priority: explicit `pinned` bool > valid `absorbed_into` hub > type default (`user`/`feedback`).
    """
    path = resolve_inside(mdir, target)
    if path is None or not path.is_file():
        return False
    meta = frontmatter_meta(path)
    if isinstance(meta.get("pinned"), bool):
        return meta["pinned"]
    if has_valid_hub(mdir, meta):
        return False
    kind = (meta.get("type") or "").lower()
    return kind in {"user", "feedback"}


def is_cold_eligible(mdir: Path, target: str) -> bool:
    """Decide whether an archived topic may move to cold `.md.off` storage."""
    path = resolve_inside(mdir, target)
    if path is None or not path.is_file():
        return False
    meta = frontmatter_meta(path)
    if meta.get("pinned") is True:
        return False
    kind = (meta.get("type") or "").lower()
    if kind in {"project", "reference"}:
        return True
    return has_valid_hub(mdir, meta)


# --------------------------------------------------------------- digest


def pointer_matches(line: str, file_name: str) -> bool:
    pointer = parse_pointer(line)
    return pointer is not None and os.path.normpath(pointer["target"]) == os.path.normpath(file_name)


def parse_sections(text: str) -> list[dict]:
    sections: list[dict] = [{"title": "", "lines": []}]
    records, _errors = catalog_records(text)
    for line in records:
        match = HEADING_RE.match(line)
        if match:
            sections.append({"title": line.rstrip(), "lines": []})
        else:
            sections[-1]["lines"].append(line)
    return sections


def render_pointer(pointer: dict, mdir: Path, hook_chars: int) -> str:
    path = target_path(mdir, pointer["target"])
    link = str(path)
    hook = pointer["hook"]
    if len(hook) > hook_chars:
        hook = hook[:hook_chars].rstrip() + "…"
    suffix = f" — {hook}" if hook else ""
    return f"- [{pointer['title']}]({link}){suffix}"


def build_digest(root: Path, mdir: Path, text: str) -> str:
    header = (
        "# Shared agent memory digest\n"
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n"
        f"Project: {root}\n"
        f"Canonical index: {mdir / 'MEMORY.md'}\n"
        f"Budget: {DIGEST_LINES} lines / {DIGEST_UNITS} UTF-16 units "
        "(mirrors Claude Code's startup limit).\n"
        "All harnesses share this store. Read the canonical index and topic files for detail.\n"
        "---\n"
    )

    pinned: list[tuple[str, dict | str]] = []
    project: list[dict] = []
    project_notes: list[str] = []

    for section in parse_sections(text):
        title = section["title"]
        if title == "## Project":
            for line in section["lines"]:
                pointer = parse_pointer(line)
                if pointer is None:
                    if line.strip():
                        project_notes.append(line.rstrip())
                    continue
                if store_relative(mdir, pointer["target"]) == "MEMORY-archive.md":
                    continue
                if is_pinned(mdir, pointer["target"]):
                    pinned.append(("pointer", pointer))
                else:
                    project.append(pointer)
        else:
            if title:
                pinned.append(("raw", title))
            for line in section["lines"]:
                pointer = parse_pointer(line)
                if pointer is not None:
                    if store_relative(mdir, pointer["target"]) == "MEMORY-archive.md":
                        continue
                    if is_pinned(mdir, pointer["target"]):
                        pinned.append(("pointer", pointer))
                    else:
                        project.append(pointer)
                elif line.strip():
                    pinned.append(("raw", line.rstrip()))

    # Newest project entries first. Fall back to index order for missing files.
    order = {id(item): index for index, item in enumerate(project)}
    def mtime(item: dict) -> float:
        path = resolve_inside(mdir, item["target"])
        try:
            return path.stat().st_mtime if path and path.is_file() else 0.0
        except OSError:
            return 0.0
    project.sort(key=lambda item: (mtime(item), -order[id(item)]), reverse=True)

    def render_item(item: tuple[str, dict | str] | dict, hook_chars: int) -> str:
        if isinstance(item, dict):
            return render_pointer(item, mdir, hook_chars)
        kind, value = item
        if kind == "pointer":
            return render_pointer(value, mdir, hook_chars)
        return str(value)[: max(hook_chars, 80)]

    def compose(hook_chars: int, project_count: int, pinned_count: int) -> str:
        lines = header.splitlines()
        lines.extend(render_item(item, hook_chars) for item in pinned[:pinned_count])
        notes = [line[:MAX_HOOK_CHARS] for line in project_notes[:2]]
        lines.extend(notes)
        lines.append("")
        lines.append("## Recent project memories (newest first)")
        lines.extend(render_item(item, hook_chars) for item in project[:project_count])
        omitted_project = max(0, len(project) - project_count)
        omitted_pinned = max(0, len(pinned) - pinned_count)
        omitted_notes = max(0, len(project_notes) - len(notes))
        if omitted_project or omitted_pinned or omitted_notes:
            notes_out = []
            if omitted_project:
                notes_out.append(f"{omitted_project} older project entries")
            if omitted_pinned:
                notes_out.append(f"{omitted_pinned} pinned entries")
            if omitted_notes:
                notes_out.append(f"{omitted_notes} free-text notes")
            lines.append("")
            lines.append(f"… omitted from this digest: {', '.join(notes_out)}.")
            lines.append("Read the canonical index for the complete list.")
        return "\n".join(lines) + "\n"

    best: tuple[int, int, str] | None = None
    for hook_chars in (20, 30, 40, 55, 70, 90, 120, 160, 200):
        for project_count in range(len(project), -1, -1):
            digest = compose(hook_chars, project_count, len(pinned))
            if (
                len(digest.splitlines()) <= DIGEST_LINES
                and utf16_units(digest) <= DIGEST_UNITS
            ):
                if best is None or project_count > best[0] or (
                    project_count == best[0] and hook_chars > best[1]
                ):
                    best = (project_count, hook_chars, digest)
                break
    if best is not None:
        return best[2]

    # Pinned entries alone do not fit: keep as many as possible and say so.
    for pinned_count in range(len(pinned), -1, -1):
        digest = compose(20, 0, pinned_count)
        if (
            len(digest.splitlines()) <= DIGEST_LINES
            and utf16_units(digest) <= DIGEST_UNITS
        ):
            return digest
    return compose(20, 0, 0)


# --------------------------------------------------------------- health


def compute_health(root: Path, mdir: Path, data: bytes, text: str) -> dict:
    lines, line_errors = catalog_records(text)
    index_pointers: list[dict] = []
    for line in lines:
        pointer = parse_pointer(line)
        if pointer is not None:
            index_pointers.append(pointer)

    archive_pointers: list[dict] = []
    malformed: list[str] = []
    archive_file = mdir / "MEMORY-archive.md"
    archive_error = None
    archive_text = ""
    try:
        archive_text = read_catalog(mdir, "MEMORY-archive.md")
        if archive_text:
            archive_records, archive_errors = catalog_records(archive_text)
            line_errors.extend(archive_errors)
            for line in archive_records:
                pointer = parse_pointer(line)
                if pointer is not None:
                    archive_pointers.append(pointer)
                elif re.match(r"^\s*[-*]\s+", line) and "](" in line and ".md" in line:
                    malformed.append(line.strip()[:200])
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        archive_error = f"cannot read {archive_file}: {exc}"

    for line in lines:
        if (
            parse_pointer(line) is None
            and re.match(r"^\s*[-*]\s+", line)
            and "](" in line
            and ".md" in line
        ):
            malformed.append(line.strip()[:200])

    pointers = index_pointers + archive_pointers
    target_ids: list[tuple] = []
    target_labels: dict[tuple, str] = {}
    missing: list[str] = []
    invalid: list[str] = list(line_errors)
    for pointer in pointers:
        resolved = resolve_inside(mdir, pointer["target"])
        label = store_relative(mdir, pointer["target"])
        raw_target = pointer["target"]
        if raw_target != "MEMORY-archive.md":
            if not valid_memory_name(raw_target):
                invalid.append(raw_target)
        native_target = NATIVE_POINTER_RE.match(pointer["raw"])
        if native_target is None or native_target.group(1) != raw_target:
            invalid.append(pointer["raw"][:200])
        if resolved is None:
            missing.append(pointer["target"])
            target_ids.append(("path", label))
            target_labels[("path", label)] = label
            continue
        if resolved.is_file():
            identity = file_identity(resolved)
        else:
            identity = ("path", label)
            missing.append(pointer["target"])
        target_ids.append(identity)
        target_labels.setdefault(identity, label)

    duplicates = sorted(
        target_labels[identity]
        for identity in set(target_ids)
        if target_ids.count(identity) > 1
    )

    indexed_ids = set(target_ids)
    all_files: list[str] = []
    file_ids: dict[str, tuple] = {}
    if mdir.is_dir():
        for path in mdir.rglob("*.md"):
            if path.name in {"MEMORY.md", "MEMORY-archive.md"} or path.is_symlink() or not path.is_file():
                continue
            try:
                relative = os.path.normpath(str(path.relative_to(mdir)))
            except ValueError:
                continue
            all_files.append(relative)
            file_ids[relative] = file_identity(path)
    unindexed = sorted(
        relative for relative in all_files if file_ids[relative] not in indexed_ids
    )
    over_file_limit = len(all_files) + 1 > MAX_MEMORY_FILES
    pinned_outside_scan = 0
    if over_file_limit:
        ordered = sorted(
            all_files,
            key=lambda rel: (mdir / rel).stat().st_mtime
            if (mdir / rel).is_file()
            else 0.0,
            reverse=True,
        )
        for relative in ordered[MAX_MEMORY_FILES - 1 :]:
            if is_pinned(mdir, relative):
                pinned_outside_scan += 1
    cold_files: list[str] = []
    if mdir.is_dir():
        for path in mdir.rglob("*.md.off"):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                cold_files.append(os.path.normpath(str(path.relative_to(mdir))))
            except ValueError:
                continue
    cold_unlisted = sorted(relative for relative in cold_files if relative not in archive_text)
    hot_set = set(all_files)
    cold_collisions = sorted(
        cf[:-4] for cf in cold_files if cf.endswith(".off") and cf[:-4] in hot_set
    )
    security_issues = security.scan_store(mdir, include_cold=False)

    pinned_entries = 0
    pinned_units = 0
    for pointer in index_pointers:
        if store_relative(mdir, pointer["target"]) == "MEMORY-archive.md":
            continue
        if is_pinned(mdir, pointer["target"]):
            pinned_entries += 1
            pinned_units += utf16_units(pointer["raw"] + "\n")

    warnings: list[str] = []
    if unindexed:
        warnings.append(f"{len(unindexed)} topic files are not indexed")
    if over_file_limit:
        warnings.append(
            f"{len(all_files) + 1} memory files exceed the {MAX_MEMORY_FILES}-file limit"
        )
    if pinned_outside_scan:
        warnings.append(
            f"{pinned_outside_scan} pinned topics may fall outside the OpenCode scan"
        )
    if cold_unlisted:
        warnings.append(
            f"{len(cold_unlisted)} cold files are not listed in MEMORY-archive.md"
        )
    if cold_collisions:
        warnings.append(
            f"{len(cold_collisions)} topics exist in both hot .md and cold .md.off"
        )
    if security_issues:
        warnings.append(
            f"{len(security_issues)} memory files triggered security scan findings"
        )
    if pinned_units > int(COMPACT_TARGET_UNITS * 0.7):
        warnings.append(
            f"pinned startup entries use {pinned_units} UTF-16 units (>70% of {COMPACT_TARGET_UNITS} compact target)"
        )

    units = utf16_units(text)
    ok = (
        not missing
        and not duplicates
        and not malformed
        and not archive_error
        and not unindexed
        and not invalid
        and not cold_unlisted
        and not cold_collisions
        and not security_issues
    )
    return {
        "ok": ok,
        "project": str(root),
        "memory_dir": str(mdir),
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "warnings": warnings,
        "error": archive_error,
        "index": {
            "lines": len(lines),
            "utf16_units": units,
            "bytes": len(data),
            "line_limit": ENTRYPOINT_LINES,
            "unit_limit": ENTRYPOINT_UNITS,
            "over_claude_load_limit": len(lines) > ENTRYPOINT_LINES or units > ENTRYPOINT_UNITS,
            "pinned_entries": pinned_entries,
            "pinned_units": pinned_units,
            "sha256": hashlib.sha256(data).hexdigest(),
        },
        "links": {
            "total": len(pointers),
            "index": len(index_pointers),
            "archive": len(archive_pointers),
            "missing": missing,
            "duplicates": duplicates,
            "invalid": invalid,
            "malformed": malformed[:20],
        },
        "files": {
            "total": len(all_files) + 1,
            "limit": MAX_MEMORY_FILES,
            "over_limit": over_file_limit,
            "pinned_outside_scan": pinned_outside_scan,
            "unindexed": unindexed,
            "cold": len(cold_files),
            "cold_unlisted": cold_unlisted,
            "cold_collisions": cold_collisions,
        },
        "security": security_issues,
    }


def failed_health(root: Path, mdir: Path, error: str) -> dict:
    return {
        "ok": False,
        "project": str(root),
        "memory_dir": str(mdir),
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "error": error,
    }


def cache_dir(root: Path) -> Path:
    key = sanitize_path(str(root))
    digest_key = hashlib.sha1(
        f"{claude_config_dir()}\0{root}".encode("utf-8")
    ).hexdigest()[:10]
    return shared_home() / "projects" / f"{key}-{digest_key}"


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_health(root: Path, result: dict) -> Path:
    path = cache_dir(root) / "health.json"
    atomic_write(path, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return path


class Lock:
    """Process-reentrant advisory flock protecting canonical memory writes."""

    _depth: int = 0
    _handle: Any = None

    def __enter__(self) -> None:
        if Lock._depth == 0:
            lf = lock_file()
            lf.parent.mkdir(parents=True, exist_ok=True)
            handle = open(lf, "a+")
            fcntl.flock(handle, fcntl.LOCK_EX)
            Lock._handle = handle
        Lock._depth += 1

    def __exit__(self, exc_type, exc, tb) -> None:
        Lock._depth = max(0, Lock._depth - 1)
        if Lock._depth == 0 and Lock._handle is not None:
            try:
                fcntl.flock(Lock._handle, fcntl.LOCK_UN)
            finally:
                Lock._handle.close()
                Lock._handle = None


# -------------------------------------------------------------- commands


def cmd_path(root: Path, scope: str = "project") -> int:
    print(resolve_store_dir(root, scope))
    return 0


def cmd_index(root: Path, scope: str = "project") -> int:
    _, text, error = read_index(root, scope=scope)
    if error:
        print(error, file=sys.stderr)
        return 1
    sys.stdout.write(text)
    return 0


def cmd_digest(root: Path, scope: str = "project") -> int:
    mdir = resolve_store_dir(root, scope)
    data, text, error = read_index_dir(mdir)
    if error:
        print(error, file=sys.stderr)
        return 1
    result = compute_health(root, mdir, data, text)
    if not result["ok"]:
        print(
            f"cannot build digest: missing={len(result['links']['missing'])} "
            f"duplicates={len(result['links']['duplicates'])} "
            f"malformed={len(result['links']['malformed'])} "
            f"invalid={len(result['links']['invalid'])} "
            f"unindexed={len(result['files']['unindexed'])} "
            f"security={len(result.get('security', []))} "
            f"error={result.get('error')}",
            file=sys.stderr,
        )
        return 1
    digest = build_digest(root, mdir, text)
    if (
        len(digest.splitlines()) > DIGEST_LINES
        or utf16_units(digest) > DIGEST_UNITS
    ):
        print("digest exceeds its own budget", file=sys.stderr)
        return 1
    sys.stdout.write(digest)
    return 0


def cmd_show(root: Path, name: str, scope: str = "project") -> int:
    mdir = resolve_store_dir(root, scope)
    if not name.endswith((".md", ".md.off")):
        print("show only serves .md or .md.off files", file=sys.stderr)
        return 2
    path = resolve_inside(mdir, name)
    if path is None:
        print("refusing path outside the memory directory", file=sys.stderr)
        return 2
    if not path.is_file():
        cold = resolve_inside(mdir, name + ".off")
        if cold is not None and cold.is_file():
            path = cold
        else:
            print(f"not found: {path}", file=sys.stderr)
            return 1
    sys.stdout.write(path.read_text(encoding="utf-8"))
    return 0


def cmd_search(root: Path, query: str) -> int:
    """Search every topic, including files outside the plugin's 200-file scan."""
    mdir = expected_memory_dir(root)
    if not mdir.is_dir():
        print(f"memory directory not found: {mdir}", file=sys.stderr)
        return 1
    needle = query.casefold()
    matches = 0
    paths = list(mdir.rglob("*.md")) + list(mdir.rglob("*.md.off"))
    for path in sorted(paths):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            for number, line in enumerate(
                path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
            ):
                if needle in line.casefold():
                    print(f"{path}:{number}:{line.strip()[:300]}")
                    matches += 1
                    if matches >= 200:
                        print("… 200 matches shown; narrow the query", file=sys.stderr)
                        return 0
        except OSError:
            continue
    if matches == 0:
        print(f"no matches for {query!r}", file=sys.stderr)
        return 1
    return 0


def cmd_check(root: Path) -> int:
    mdir = expected_memory_dir(root)
    with Lock():
        data, text, error = read_index(root)
        result = failed_health(root, mdir, error) if error else compute_health(root, mdir, data, text)
        path = write_health(root, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"health: {path}", file=sys.stderr)
    return 0 if result["ok"] else 1


def reconcile_archive(mdir: Path) -> int:
    """Drop archive pointers that are now active or whose topic is gone."""
    index_text, archive_text = read_catalogs(mdir)
    if not archive_text.strip():
        return 0
    index_records, index_errors = catalog_records(index_text)
    archive_records, archive_errors = catalog_records(archive_text)
    if index_errors or archive_errors:
        return 0
    index_targets = set()
    index_ids = set()
    for line in index_records:
        pointer = parse_pointer(line)
        if pointer is None:
            continue
        native = NATIVE_POINTER_RE.match(line)
        if native is None or native.group(1) != pointer["target"]:
            continue
        if pointer["target"] != "MEMORY-archive.md" and not valid_memory_name(pointer["target"]):
            continue
        index_targets.add(store_relative(mdir, pointer["target"]))
        path = resolve_inside(mdir, pointer["target"])
        if path is not None and path.is_file():
            index_ids.add(file_identity(path))
    output: list[str] = []
    seen: set[tuple] = set()
    removed = 0
    for line in archive_records:
        pointer = parse_pointer(line)
        if pointer is None:
            output.append(line)
            continue
        native = NATIVE_POINTER_RE.match(line)
        if native is None or native.group(1) != pointer["target"]:
            output.append(line)
            continue
        relative = store_relative(mdir, pointer["target"])
        path = resolve_inside(mdir, pointer["target"])
        if path is None or not path.is_file():
            removed += 1
            continue
        identity = file_identity(path)
        if relative in index_targets or identity in index_ids or identity in seen:
            removed += 1
            continue
        seen.add(identity)
        output.append(line)
    if removed:
        atomic_write(mdir / "MEMORY-archive.md", "\n".join(output) + "\n")
    return removed


def retarget_pointer_target(line: str, old: str, new: str) -> str | None:
    matches = [
        match
        for match in re.finditer(r"\]\(([^()\s]+)\)", line)
        if match.group(1) == old
    ]
    if len(matches) != 1:
        return None
    match = matches[0]
    return line[: match.start(1)] + new + line[match.end(1) :]


def file_identity(path: Path) -> tuple:
    try:
        stat = path.stat()
        return ("inode", stat.st_dev, stat.st_ino)
    except OSError:
        return ("path", os.path.normpath(str(path)))


def reconcile_index_duplicates(mdir: Path) -> tuple[int, int]:
    """Keep one active pointer per file, preferring the on-disk spelling."""
    index_text = read_catalog(mdir, "MEMORY.md")
    records, record_errors = catalog_records(index_text)
    if record_errors:
        return 0, 0
    seen: dict[tuple, tuple[int, str]] = {}
    output: list[str] = []
    removed = 0
    changed = False
    for line in records:
        pointer = parse_pointer(line)
        if pointer is not None:
            native = NATIVE_POINTER_RE.match(line)
            if native is None or native.group(1) != pointer["target"]:
                output.append(line)
                continue
            if pointer["target"] != "MEMORY-archive.md" and not valid_memory_name(pointer["target"]):
                output.append(line)
                continue
            original_target = pointer["target"]
            path = resolve_inside(mdir, pointer["target"])
            if path is not None and path.is_file():
                key = file_identity(path)
            else:
                key = ("path", store_relative(mdir, pointer["target"]))
            try:
                actual = actual_relative(mdir, path) if path is not None and path.is_file() else pointer["target"]
            except RuntimeError:
                actual = pointer["target"]
            if key in seen:
                kept, kept_target = seen[key]
                if (
                    os.path.normpath(kept_target) != actual
                    and os.path.normpath(original_target) == actual
                ):
                    output[kept] = line
                    seen[key] = (kept, original_target)
                removed += 1
                continue
            seen[key] = (len(output), original_target)
            if os.path.normpath(pointer["target"]) != actual:
                candidate_line = retarget_pointer_target(
                    line, pointer["target"], actual
                )
                if candidate_line is not None:
                    candidate_native = NATIVE_POINTER_RE.match(candidate_line)
                    candidate_helper = parse_pointer(candidate_line)
                    if (
                        candidate_native is not None
                        and candidate_helper is not None
                        and candidate_native.group(1) == actual
                        and candidate_helper["target"] == actual
                    ):
                        line = candidate_line
                        changed = True
        output.append(line)
    if removed or changed:
        atomic_write(mdir / "MEMORY.md", "\n".join(output) + "\n")
    return removed, changed


def reconcile_orphans(mdir: Path) -> int:
    """Re-index topic files whose catalog pointer was lost by a native writer."""
    index_text, archive_text = read_catalogs(mdir)
    _, index_errors = catalog_records(index_text)
    _, archive_errors = catalog_records(archive_text)
    if index_errors or archive_errors:
        return 0
    indexed_ids = {
        file_identity(resolve_inside(mdir, pointer["target"]))
        for text in (index_text, archive_text)
        for pointer in (parse_pointer(line) for line in text.splitlines())
        if pointer is not None and resolve_inside(mdir, pointer["target"]) is not None
    }
    index_has_archive = any(
        store_relative(mdir, pointer["target"]) == "MEMORY-archive.md"
        for pointer in (parse_pointer(line) for line in index_text.splitlines())
        if pointer is not None
    )
    added = 0
    skipped = 0
    for path in sorted(mdir.rglob("*.md")):
        if (
            path.name in {"MEMORY.md", "MEMORY-archive.md"}
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        identity = file_identity(path)
        if identity in indexed_ids:
            continue
        relative = os.path.normpath(str(path.relative_to(mdir)))
        if not valid_memory_name(relative):
            skipped += 1
            continue
        fields = frontmatter_fields(path)
        name = " ".join(re.sub(r"[\[\]\r\n]+", " ", fields.get("name") or path.stem).split())
        description = " ".join((fields.get("description") or name).split())
        line = f"- [{name}]({relative}) — {description[:MAX_HOOK_CHARS]}"
        pointer = parse_pointer(line)
        if pointer is None or os.path.normpath(pointer["target"]) != relative:
            skipped += 1
            continue
        trial = append_to_project_section(index_text, line)
        if (
            len(trial.splitlines()) <= ENTRYPOINT_LINES
            and utf16_units(trial) <= ENTRYPOINT_UNITS
        ):
            index_text = trial
        elif index_has_archive:
            archive_text = append_pointer_line(archive_text, line)
        else:
            skipped += 1
            continue
        indexed_ids.add(identity)
        added += 1
    if added:
        atomic_write(mdir / "MEMORY.md", index_text)
        if archive_text:
            atomic_write(mdir / "MEMORY-archive.md", archive_text)
    if skipped:
        print(
            f"reconcile: {skipped} topic files could not be represented safely",
            file=sys.stderr,
        )
    return added


def cmd_sync(root: Path) -> int:
    mdir = expected_memory_dir(root)
    with Lock():
        data, text, error = read_index(root)
        if error:
            result = failed_health(root, mdir, error)
            write_health(root, result)
            print(f"FAILED: {error}")
            return 1

        result = compute_health(root, mdir, data, text)
        if not result["ok"]:
            write_health(root, result)
            links = result["links"]
            print(
                f"FAILED validation: missing={len(links['missing'])} "
                f"duplicates={len(links['duplicates'])} "
                f"malformed={len(links['malformed'])} "
                f"invalid={len(links['invalid'])} "
                f"unindexed={len(result['files']['unindexed'])} error={result.get('error')}"
            )
            return 1

        digest = build_digest(root, mdir, text)
        if (
            len(digest.splitlines()) > DIGEST_LINES
            or utf16_units(digest) > DIGEST_UNITS
        ):
            print("FAILED: digest exceeds its own budget", file=sys.stderr)
            return 1
        target = cache_dir(root)
        write_health(root, result)
        atomic_write(target / "digest.md", digest)

        index = result["index"]
        links = result["links"]
        print(
            f"synced {target} | index {index['lines']} lines / "
            f"{index['utf16_units']} units | over_limit={index['over_claude_load_limit']} | "
            f"missing_links={len(links['missing'])} | duplicates={len(links['duplicates'])} | "
            f"malformed={len(links['malformed'])} | "
            f"invalid={len(links['invalid'])} | "
            f"unindexed={len(result['files']['unindexed'])}"
        )
    try:
        from . import sessions

        if sessions.configured_count() > 0:
            sessions.get_recent_sessions_block(root, ttl_s=-1, refresh_deadline_s=2.0)
    except Exception:
        pass
    return 0


def valid_memory_name(name: str) -> bool:
    if not name.endswith(".md") or os.path.isabs(name) or name.startswith(("/", "\\")):
        return False
    if "\\" in name:
        return False
    if re.match(r"^[A-Za-z]:", name):
        return False
    if "\0" in name or any(char.isspace() for char in name) or JS_WS_ANY.search(name):
        return False
    if any(char in name for char in "()<>[]"):
        return False
    segments = name.replace("\\", "/").split("/")
    for segment in segments:
        if (
            not segment
            or segment in {".", ".."}
            or ".." in segment
            or segment.startswith(".")
        ):
            return False
    reserved = segments[-1].lower()
    if reserved in {"memory.md", "memory-archive.md"}:
        return False
    return True


def _normalize_aliases(aliases: list[str] | str | None) -> list[str] | None:
    if aliases is None:
        return None
    raw = [aliases] if isinstance(aliases, str) else list(aliases)
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw:
        for part in str(item).split(","):
            val = " ".join(part.split())
            if val and val.casefold() not in seen:
                cleaned.append(val)
                seen.add(val.casefold())
    return cleaned


def _remove_cold_archive_line(archive_text: str, cold_rel: str) -> str:
    """Remove a `(cold: `<cold_rel>`)` entry from MEMORY-archive.md when reactivating a topic."""
    token = f"(cold: `{cold_rel}`)"
    lines = [line for line in archive_text.splitlines() if token not in line]
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def cmd_save(
    root: Path,
    file_name: str,
    name: str,
    description: str,
    kind: str,
    title: str | None,
    content: str,
    source: str | None = None,
    *,
    aliases: list[str] | str | None = None,
    pinned: bool | None = None,
    absorbed_into: str | None = None,
    scope: str = "project",
    create_only: bool = False,
) -> int:
    file_name = os.path.normpath(file_name)
    if not valid_memory_name(file_name):
        print(f"invalid memory file name: {file_name}", file=sys.stderr)
        return 2
    if kind not in {"user", "feedback", "project", "reference"}:
        print(f"invalid type: {kind}", file=sys.stderr)
        return 2
    if scope not in {"project", "global"}:
        print(f"invalid scope: {scope} (expected 'project' or 'global')", file=sys.stderr)
        return 2
    name = " ".join(name.split())
    description = " ".join(description.split())
    if not name:
        print("memory name is required", file=sys.stderr)
        return 2
    if not description:
        print("memory description is required", file=sys.stderr)
        return 2
    if len(content.encode("utf-8")) > 40_000:
        print("memory content exceeds the 40,000-byte limit", file=sys.stderr)
        return 2
    if source is not None:
        source = " ".join(source.split())
        if not source:
            source = None
        elif len(source) > SOURCE_MAX_CHARS:
            print(
                f"memory source exceeds the {SOURCE_MAX_CHARS}-character limit",
                file=sys.stderr,
            )
            return 2

    norm_aliases = _normalize_aliases(aliases)
    if absorbed_into is not None:
        absorbed_into = os.path.normpath(absorbed_into.strip())
        if not absorbed_into or absorbed_into == ".":
            absorbed_into = None
        elif not valid_memory_name(absorbed_into):
            print(f"invalid absorbed_into hub filename: {absorbed_into}", file=sys.stderr)
            return 2

    # Security gate: reject credentials, hidden control/bidi chars, and spoofed framing tags.
    sec_findings = security.validate_write_fields(
        {
            "file": file_name,
            "name": name,
            "description": description,
            "title": title,
            "source": source,
            "aliases": ", ".join(norm_aliases) if norm_aliases else None,
            "content": content,
        }
    )
    if sec_findings:
        summary = "; ".join(f"{f['field']}: {f['detail']}" for f in sec_findings[:5])
        print(f"security gate rejected write: {summary}", file=sys.stderr)
        return 2

    mdir = resolve_store_dir(root, scope)
    mdir.mkdir(parents=True, exist_ok=True)
    if absorbed_into is not None:
        hub_path = resolve_inside(mdir, absorbed_into)
        if hub_path is None or not hub_path.is_file():
            print(f"absorbed_into hub does not exist in store: {absorbed_into}", file=sys.stderr)
            return 2

    candidate = resolve_inside(mdir, file_name)
    if candidate is not None and candidate.is_file():
        try:
            file_name = actual_relative(mdir, candidate)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if not valid_memory_name(file_name):
            print(f"resolved memory name is not representable: {file_name}", file=sys.stderr)
            return 2
        for catalog in (mdir / "MEMORY.md", mdir / "MEMORY-archive.md"):
            if catalog.is_file() and candidate.samefile(catalog):
                print("topic shares file identity with a memory catalog", file=sys.stderr)
                return 2
    title = " ".join((title or name).split())
    modified = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    line = f"- [{title}]({file_name}) — {description[:MAX_HOOK_CHARS]}"
    if (
        re.search(r"[\[\]]", title)
        or line.count("](") != 1
        or not pointer_matches(line, file_name)
    ):
        print("title cannot be represented as a single index pointer", file=sys.stderr)
        return 2

    with Lock():
        try:
            index_text, archive_text = read_catalogs(mdir)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"cannot read memory catalogs: {exc}", file=sys.stderr)
            return 1
        topic = resolve_inside(mdir, file_name)
        if topic is None:
            print(f"memory path resolves outside the store: {file_name}", file=sys.stderr)
            return 2
        if topic.is_file():
            for catalog in (mdir / "MEMORY.md", mdir / "MEMORY-archive.md"):
                if catalog.is_file() and topic.samefile(catalog):
                    print("topic shares file identity with a memory catalog", file=sys.stderr)
                    return 2

        # Hot/cold collision protection: reactivate cleanly if `<file>.off` exists.
        cold_shadow = resolve_inside(mdir, file_name + ".off")
        if create_only and (topic.is_file() or (cold_shadow is not None and cold_shadow.is_file())):
            print(f"topic already exists (create_only): {file_name}", file=sys.stderr)
            return 1
        reactivated_cold = False
        existing = None
        if topic.is_file():
            try:
                existing = read_topic(topic)
            except UnicodeDecodeError as exc:
                print(f"cannot decode {topic} as UTF-8: {exc}", file=sys.stderr)
                return 1
        elif cold_shadow is not None and cold_shadow.is_file():
            try:
                existing = read_topic(cold_shadow)
                reactivated_cold = True
            except UnicodeDecodeError as exc:
                print(f"cannot decode cold topic {cold_shadow} as UTF-8: {exc}", file=sys.stderr)
                return 1

        try:
            merged = merge_topic(
                existing,
                name,
                description,
                kind,
                modified,
                content,
                source,
                aliases=norm_aliases,
                pinned=pinned,
                absorbed_into=absorbed_into,
            )
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if len(merged.encode("utf-8")) > 40_000:
            print("memory file with frontmatter exceeds the 40,000-byte limit", file=sys.stderr)
            return 2
        same = False
        if existing is not None and not reactivated_cold:
            old_meta = frontmatter_meta(topic)
            parts = split_frontmatter(existing)
            old_body = parts[1] if parts is not None else existing
            native_ok = False
            if parts is not None:
                native = native_fields(parts[0])
                native_ok = (
                    native.get("name") == name
                    and native.get("description") == description
                    and native.get("type") == kind
                    and (source is None or native.get("source") == source)
                )
            same = (
                native_ok
                and " ".join((old_meta.get("name") or "").split()) == name
                and " ".join((old_meta.get("description") or "").split()) == description
                and old_meta.get("type") == kind
                and (source is None or old_meta.get("source") == source)
                and (norm_aliases is None or old_meta.get("aliases") == norm_aliases)
                and (pinned is None or old_meta.get("pinned") is pinned)
                and (absorbed_into is None or old_meta.get("absorbed_into") == absorbed_into)
                and old_body.strip() == content.strip()
            )
        if not same:
            atomic_write(topic, merged)
        if reactivated_cold and cold_shadow is not None and cold_shadow.is_file():
            cold_shadow.unlink()
            archive_text = _remove_cold_archive_line(archive_text, file_name + ".off")
            if (mdir / "MEMORY-archive.md").is_file():
                atomic_write(mdir / "MEMORY-archive.md", archive_text)
        try:
            updated, catalog = update_catalogs(
                mdir, file_name, line, index_text, archive_text, kind=kind
            )
        except Exception as exc:
            print(f"topic written but catalog update failed: {exc}", file=sys.stderr)
            return 1

    print(
        json.dumps(
            {
                "file": str(topic),
                "catalog": catalog,
                "updated": updated,
                "scope": scope,
            }
        )
    )
    if scope == "global":
        if index_over_budget(
            mdir,
            line_limit=GLOBAL_ENTRYPOINT_LINES,
            target_units=GLOBAL_ENTRYPOINT_UNITS,
        ):
            print(
                f"warning: global MEMORY.md exceeds {GLOBAL_ENTRYPOINT_LINES} lines / "
                f"{GLOBAL_ENTRYPOINT_UNITS} UTF-16 units",
                file=sys.stderr,
            )
        return 0
    if index_over_budget(mdir):
        if compact_index(root, True) != 0:
            print("save committed but the startup index is still over budget", file=sys.stderr)
            return 1
    data, text, error = read_index(root)
    if not error:
        result = compute_health(root, mdir, data or b"", text or "")
        if result.get("files", {}).get("over_limit"):
            if cold_store(root, True) != 0:
                print(
                    "save committed but the memory scan is over the 200-file limit",
                    file=sys.stderr,
                )
                return 1
    return 0


def store_relative(mdir: Path, target: str) -> str:
    path = target_path(mdir, target)
    if os.path.isabs(target):
        try:
            return os.path.normpath(os.path.relpath(os.path.abspath(path), os.path.abspath(mdir)))
        except ValueError:
            return os.path.normpath(target)
    return os.path.normpath(target)


def files_same(mdir: Path, left: str, right: str) -> bool:
    left_path = resolve_inside(mdir, left)
    right_path = resolve_inside(mdir, right)
    if (
        left_path is not None
        and right_path is not None
        and left_path.is_file()
        and right_path.is_file()
    ):
        try:
            return os.path.samefile(left_path, right_path)
        except OSError:
            return False
    return store_relative(mdir, left) == store_relative(mdir, right)


def actual_relative(mdir: Path, path: Path) -> str:
    try:
        relative = path.relative_to(mdir)
    except ValueError:
        return os.path.normpath(str(path))
    current = mdir
    parts: list[str] = []
    for part in relative.parts:
        target = current / part
        actual = part
        try:
            entries = list(current.iterdir())
        except OSError:
            entries = []
        exact = False
        for entry in entries:
            if entry.name == part:
                actual = entry.name
                exact = True
                break
        if not exact:
            matches = []
            for entry in entries:
                try:
                    if entry.samefile(target):
                        matches.append(entry)
                except OSError:
                    continue
            preferred = [entry for entry in matches if entry.name.casefold() == part.casefold()]
            if preferred:
                actual = preferred[0].name
            elif len(matches) == 1:
                actual = matches[0].name
            elif len(matches) > 1:
                raise RuntimeError(f"ambiguous filename spelling for {part}")
        parts.append(actual)
        current = current / actual
    return os.path.normpath("/".join(parts))


def find_pointer_line(text: str, mdir: Path, target: str) -> int | None:
    wanted = store_relative(mdir, target)
    for index, line in enumerate(text.splitlines()):
        pointer = parse_pointer(line)
        if pointer is not None and (
            store_relative(mdir, pointer["target"]) == wanted
            or files_same(mdir, pointer["target"], target)
        ):
            return index
    return None


def replace_pointer_line(text: str, mdir: Path, target: str, new_line: str) -> tuple[str, bool]:
    lines = text.splitlines()
    index = find_pointer_line(text, mdir, target)
    if index is None:
        return text, False
    lines[index] = new_line
    return "\n".join(lines) + "\n", True


def append_pointer_line(text: str, line: str) -> str:
    text = text.rstrip()
    if text:
        text += "\n"
    return text + line + "\n"


def emit_frontmatter(data: dict) -> str:
    """Emit one physical line per field, in the format the native reader reads."""
    def inline(value) -> str:
        if isinstance(value, str):
            return (
                json.dumps(value, ensure_ascii=False)
                .replace("\u2028", "\\u2028")
                .replace("\u2029", "\\u2029")
            )
        if isinstance(value, bool):
            return "true" if value else "false"
        if value is None:
            return "null"
        if isinstance(value, (datetime.date, datetime.datetime)):
            return value.isoformat()
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            if math.isnan(value):
                return ".nan"
            if math.isinf(value):
                return ".inf" if value > 0 else "-.inf"
            text = repr(value)
            if "e" in text or "E" in text:
                mantissa, exponent = re.split("[eE]", text, maxsplit=1)
                if "." not in mantissa:
                    mantissa += ".0"
                text = f"{mantissa}e{exponent}"
            return text
        if isinstance(value, (dict, list, set)) and yaml is not None:
            return yaml.safe_dump(
                value,
                default_flow_style=True,
                allow_unicode=True,
                width=10**9,
                sort_keys=False,
            ).strip()
        raise RuntimeError(
            f"unsupported frontmatter value type {type(value).__name__}; refusing"
        )

    def key_text(key) -> str:
        if isinstance(key, str):
            if key in {"name", "description", "metadata", "type", "modified"}:
                return key
            if (
                key == ""
                or key != key.strip()
                or JS_WS_START.search(key)
                or JS_WS_END.search(key)
                or re.match(r"^(true|false|null|yes|no|on|off|~)$", key, re.I)
                or re.match(r"^-?\d", key)
                or re.search(r"[:#\s\[\]{},&*!|>'\"%@`]", key)
            ):
                return json.dumps(key, ensure_ascii=False)
            return key
        if isinstance(key, bool):
            return "true" if key else "false"
        if key is None:
            return "null"
        if isinstance(key, (datetime.date, datetime.datetime)):
            return key.isoformat()
        if isinstance(key, (int, float)):
            return str(key)
        return json.dumps(str(key), ensure_ascii=False)

    lines: list[str] = []
    for key, value in data.items():
        if key == "metadata" and isinstance(value, dict):
            lines.append("metadata:")
            for meta_key, meta_value in value.items():
                if meta_key in {"name", "description"}:
                    raise RuntimeError(
                        f"metadata.{meta_key} would shadow the native field; refusing"
                    )
                lines.append(f"  {key_text(meta_key)}: {inline(meta_value)}")
        else:
            lines.append(f"{key_text(key)}: {inline(value)}")
    fenced = f"---\n" + "\n".join(lines) + "\n---"
    if len(fenced.split("\n")) > FRONTMATTER_MAX_LINES:
        raise RuntimeError(
            f"frontmatter closing fence would be on line {len(fenced.split(chr(10)))}; "
            f"the native reader allows line {FRONTMATTER_MAX_LINES}"
        )
    return "\n".join(lines)


def unknown_mapping(data: dict) -> dict:
    result = copy.deepcopy(data)
    for key in ("name", "description", "modified", "type"):
        result.pop(key, None)
    metadata = result.get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("type", None)
        metadata.pop("modified", None)
        if not metadata:
            result.pop("metadata", None)
    return result


def native_fields(front: str) -> dict[str, str]:
    """Simulate the installed OpenCode flat frontmatter reader."""
    fields: dict[str, str] = {}
    for line in front.split("\n"):
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        key = trim_js(key)
        raw = trim_js(raw)
        value = raw
        if len(raw) >= 2 and raw[0] == raw[-1] == '"':
            try:
                decoded = json.loads(raw)
                if isinstance(decoded, str):
                    value = decoded
            except ValueError:
                pass
        elif len(raw) >= 2 and raw[0] == raw[-1] == "'":
            value = raw[1:-1].replace("''", "'")
        if key and value:
            fields[key] = value
    return fields


def merge_topic(
    existing: str | None,
    name: str,
    description: str,
    kind: str,
    modified: str,
    content: str,
    source: str | None = None,
    *,
    aliases: list[str] | None = None,
    pinned: bool | None = None,
    absorbed_into: str | None = None,
) -> str:
    """Write a topic while preserving unknown frontmatter from an existing file."""
    quoted_name = json.dumps(name, ensure_ascii=False)
    quoted_description = json.dumps(" ".join(description.split()), ensure_ascii=False)
    quoted_source = json.dumps(source, ensure_ascii=False) if source is not None else None
    normalized_description = " ".join(description.split())
    parts = split_frontmatter(existing) if existing else None
    if parts is None and existing and looks_like_header(existing):
        raise RuntimeError(
            "existing header cannot be parsed within the native 30-line window; "
            "no files were written"
        )

    if parts is not None:
        front, _body = parts
        if LOSSY_TIMESTAMP.search(front):
            raise RuntimeError(
                "frontmatter contains nanosecond timestamps that PyYAML would "
                "truncate; no files were written"
            )
        if yaml is None:
            raise RuntimeError(
                "PyYAML is required to update an existing topic's frontmatter; "
                "no files were written"
            )
        data = None
        try:
            tree = yaml.compose(front)
            if tree is not None and has_merge_keys(tree):
                raise RuntimeError("YAML merge keys are not supported")
            if tree is not None and has_lossy_timestamps(tree):
                raise RuntimeError(
                    "frontmatter timestamps have sub-microsecond precision; "
                    "refusing lossy conversion"
                )
            if tree is not None and has_colliding_keys(tree):
                raise RuntimeError("YAML keys collide after type conversion")
            # A line that starts with `---` is a YAML document separator and an
            # ambiguous native boundary; refusing is safer than losing fields.
            if any(line.startswith("---") for line in front.splitlines()):
                raise RuntimeError(
                    "ambiguous frontmatter boundary (a line starts with '---'); "
                    "no files were written"
                )
            data = yaml.safe_load(front)
        except RuntimeError:
            raise
        except Exception:
            data = None

        if isinstance(data, dict):
            original_unknown = unknown_mapping(data)
            data["name"] = name
            data["description"] = normalized_description
            if source is not None:
                data["source"] = source
            if aliases is not None:
                if aliases:
                    data["aliases"] = aliases
                else:
                    data.pop("aliases", None)
            if pinned is not None:
                data["pinned"] = pinned
            if absorbed_into is not None:
                data["absorbed_into"] = absorbed_into
            metadata = data.get("metadata")
            if isinstance(metadata, dict):
                metadata["type"] = kind
                metadata["modified"] = modified
                if isinstance(data.get("type"), str):
                    data["type"] = kind
            elif isinstance(data.get("type"), str):
                data["type"] = kind
                data["modified"] = modified
            else:
                data["metadata"] = {"type": kind, "modified": modified}
            try:
                dumped = emit_frontmatter(data)
                reparsed = yaml.safe_load(dumped)
                expected_unknown = copy.deepcopy(original_unknown)
                if source is not None:
                    expected_unknown["source"] = source
                if aliases is not None:
                    if aliases:
                        expected_unknown["aliases"] = aliases
                    else:
                        expected_unknown.pop("aliases", None)
                if pinned is not None:
                    expected_unknown["pinned"] = pinned
                if absorbed_into is not None:
                    expected_unknown["absorbed_into"] = absorbed_into
                if unknown_mapping(reparsed) != expected_unknown:
                    raise RuntimeError(
                        "unknown frontmatter values would change type or value"
                    )
                native = native_fields(dumped)
                if (
                    native.get("name") != name
                    or native.get("description") != normalized_description
                    or native.get("type") != kind
                    or (source is not None and native.get("source") != source)
                ):
                    raise RuntimeError(
                        "serialized frontmatter does not round-trip through the "
                        "native reader"
                    )
            except Exception as exc:
                raise RuntimeError(
                    f"cannot serialize frontmatter safely: {exc}; no files were written"
                )
            return "---\n" + dumped + "\n---\n\n" + content.strip() + "\n"

        # Native-valid but YAML-invalid (for example an unquoted `summary: detail`):
        # fall back to line editing and validate the finished header.
        front_lines = front.split("\n")
        saw_name = saw_description = saw_metadata = False
        saw_nested_type = saw_top_type = saw_modified = saw_top_modified = False
        saw_source = False
        in_metadata = False
        output: list[str] = []
        for line in front_lines:
            top_level = re.match(r"^([A-Za-z_-]+):", line)
            if top_level:
                in_metadata = top_level.group(1) == "metadata"
                saw_metadata = saw_metadata or in_metadata
            if re.match(r"^name:\s*", line):
                output.append(f"name: {quoted_name}")
                saw_name = True
            elif re.match(r"^description:\s*", line):
                output.append(f"description: {quoted_description}")
                saw_description = True
            elif re.match(r"^source:\s*", line):
                if source is not None:
                    output.append(f"source: {quoted_source}")
                else:
                    output.append(line)
                saw_source = True
            elif in_metadata and re.match(r"^[ \t]+type:\s*", line):
                output.append(f"  type: {kind}")
                saw_nested_type = True
            elif in_metadata and re.match(r"^[ \t]+modified:\s*", line):
                output.append(f"  modified: {modified}")
                saw_modified = True
            elif re.match(r"^type:\s*", line):
                output.append(f"type: {kind}")
                saw_top_type = True
            elif re.match(r"^modified:\s*", line):
                output.append(f"modified: {modified}")
                saw_top_modified = True
            else:
                output.append(line)
        if not saw_name:
            output.append(f"name: {quoted_name}")
        if not saw_description:
            output.append(f"description: {quoted_description}")
        if source is not None and not saw_source:
            output.append(f"source: {quoted_source}")
        if not saw_metadata and saw_top_type:
            if not saw_top_modified:
                output.append(f"modified: {modified}")
        else:
            if not saw_metadata:
                output.append("metadata:")
            if not saw_nested_type and not saw_top_type:
                output.append(f"  type: {kind}")
            if not saw_modified and not saw_top_modified:
                output.append(f"  modified: {modified}")
        front_out = "\n".join(output)
        if not fenced_header_ok(front_out):
            raise RuntimeError(
                "fallback frontmatter would exceed the native 30-line window; "
                "no files were written"
            )
        native = native_fields(front_out)
        if (
            native.get("name") != name
            or native.get("description") != normalized_description
            or native.get("type") != kind
            or (source is not None and native.get("source") != source)
        ):
            raise RuntimeError(
                "fallback frontmatter does not round-trip through the native reader; "
                "no files were written"
            )
        return "---\n" + front_out + "\n---\n\n" + content.strip() + "\n"

    extra_lines = ""
    if source is not None:
        extra_lines += f"source: {quoted_source}\n"
    if aliases:
        aliases_yaml = json.dumps(aliases, ensure_ascii=False)
        extra_lines += f"aliases: {aliases_yaml}\n"
    if pinned is not None:
        extra_lines += f"pinned: {'true' if pinned else 'false'}\n"
    if absorbed_into is not None:
        extra_lines += f"absorbed_into: {json.dumps(absorbed_into, ensure_ascii=False)}\n"
    return (
        "---\n"
        f"name: {quoted_name}\n"
        f"description: {quoted_description}\n"
        "metadata:\n"
        f"  type: {kind}\n"
        f"  modified: {modified}\n"
        f"{extra_lines}"
        "---\n\n"
        f"{content.strip()}\n"
    )


def ensure_section(text: str, heading: str) -> str:
    if not text.strip():
        return f"# Memory\n\n{heading}\n"
    lines = text.splitlines()
    if any(line.strip() == heading for line in lines):
        return text
    if heading in CANONICAL_SECTION_ORDER:
        target_rank = CANONICAL_SECTION_ORDER.index(heading)
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped in CANONICAL_SECTION_ORDER and CANONICAL_SECTION_ORDER.index(stripped) > target_rank:
                insert_at = idx
                while insert_at > 0 and not lines[insert_at - 1].strip():
                    insert_at -= 1
                block = ["", heading, ""] if insert_at > 0 else [heading, ""]
                lines[insert_at:insert_at] = block
                return "\n".join(lines).rstrip() + "\n"
    return text.rstrip() + f"\n\n{heading}\n"


def ensure_project_section(text: str) -> str:
    return ensure_section(text, "## Project")


def append_to_section(text: str, heading: str, line: str) -> str:
    text = ensure_section(text, heading)
    lines = text.splitlines()
    try:
        start = next(
            index for index, value in enumerate(lines) if value.strip() == heading
        )
    except StopIteration:
        return append_pointer_line(text, line)
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("## "):
            end = index
            break
    insert_at = end
    while insert_at > start + 1 and not lines[insert_at - 1].strip():
        insert_at -= 1
    lines.insert(insert_at, line)
    return "\n".join(lines) + "\n"


def append_to_project_section(text: str, line: str) -> str:
    return append_to_section(text, "## Project", line)


def update_catalogs(
    mdir: Path,
    target: str,
    new_line: str,
    index_text: str | None = None,
    archive_text: str | None = None,
    *,
    kind: str | None = None,
) -> tuple[bool, str]:
    """Update a pointer in MEMORY.md or MEMORY-archive.md; append under matching section if absent."""
    index_file = mdir / "MEMORY.md"
    archive_file = mdir / "MEMORY-archive.md"
    if index_text is None or archive_text is None:
        index_text, archive_text = read_catalogs(mdir)

    updated, found = replace_pointer_line(index_text, mdir, target, new_line)
    if found:
        atomic_write(index_file, updated)
        return True, "index"
    updated, found = replace_pointer_line(archive_text, mdir, target, new_line)
    if found:
        atomic_write(archive_file, updated)
        return True, "archive"

    heading = SECTION_BY_KIND.get((kind or "").lower(), "## Project")
    atomic_write(index_file, append_to_section(index_text, heading, new_line))
    return False, "index"


def index_over_budget(
    mdir: Path,
    *,
    line_limit: int = ENTRYPOINT_LINES,
    target_units: int = COMPACT_TARGET_UNITS,
) -> bool:
    index_file = mdir / "MEMORY.md"
    if not index_file.is_file():
        return False
    text = index_file.read_text(encoding="utf-8", errors="replace")
    return (
        len(text.splitlines()) > line_limit
        or utf16_units(text) > target_units
    )


def cmd_index_add(
    root: Path,
    file_name: str,
    title: str | None,
    description: str | None,
) -> int:
    file_name = os.path.normpath(file_name)
    if not valid_memory_name(file_name):
        print(f"invalid memory file name: {file_name}", file=sys.stderr)
        return 2
    mdir = expected_memory_dir(root)
    path = resolve_inside(mdir, file_name)
    if path is None or not path.is_file():
        print(f"not found: {path}", file=sys.stderr)
        return 1
    try:
        file_name = actual_relative(mdir, path)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not valid_memory_name(file_name):
        print(f"resolved memory name is not representable: {file_name}", file=sys.stderr)
        return 2
    for catalog in (mdir / "MEMORY.md", mdir / "MEMORY-archive.md"):
        if catalog.is_file() and path.samefile(catalog):
            print("topic shares file identity with a memory catalog", file=sys.stderr)
            return 2

    with Lock():
        path = resolve_inside(mdir, file_name)
        if path is None or not path.is_file():
            print(f"not found: {path}", file=sys.stderr)
            return 1
        try:
            index_text, archive_text = read_catalogs(mdir)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"cannot read memory catalogs: {exc}", file=sys.stderr)
            return 1
        fields = frontmatter_fields(path)
        title = " ".join((title or fields.get("name") or Path(file_name).stem).split())
        description = " ".join(
            (description or fields.get("description") or title).split()
        )
        sec_findings = security.validate_write_fields(
            {"title": title, "description": description, "file": file_name}
        )
        if sec_findings:
            summary = "; ".join(f"{f['field']}: {f['detail']}" for f in sec_findings[:5])
            print(f"security gate rejected index-add: {summary}", file=sys.stderr)
            return 2
        hook = description[:MAX_HOOK_CHARS]
        line = f"- [{title}]({file_name}) — {hook}"
        if (
            re.search(r"[\[\]]", title)
            or line.count("](") != 1
            or not pointer_matches(line, file_name)
        ):
            print("title cannot be represented as a single index pointer", file=sys.stderr)
            return 2
        try:
            updated, catalog = update_catalogs(
                mdir, file_name, line, index_text, archive_text, kind=fields.get("type")
            )
        except Exception as exc:
            print(f"catalog update failed: {exc}", file=sys.stderr)
            return 1

    print(
        json.dumps(
            {
                "file": str(path),
                "catalog": catalog,
                "updated": updated,
            }
        )
    )
    if index_over_budget(mdir):
        if compact_index(root, True) != 0:
            print("index updated but the startup index is still over budget", file=sys.stderr)
            return 1
    return 0


def render_pointer_relative(pointer: dict, hook_chars: int) -> str:
    hook = pointer["hook"]
    if len(hook) > hook_chars:
        hook = hook[:hook_chars].rstrip() + "…"
    suffix = f" — {hook}" if hook else ""
    return f"- [{pointer['title']}]({pointer['target']}){suffix}"


def compact_index(
    root: Path, write: bool, target_units: int = COMPACT_TARGET_UNITS
) -> int:
    """Compact MEMORY.md across ALL sections using is_pinned() and absorbed_into."""
    mdir = expected_memory_dir(root)
    index_file = mdir / "MEMORY.md"
    archive_file = mdir / "MEMORY-archive.md"

    with Lock():
        data, text, error = read_index(root)
        if error:
            print(error, file=sys.stderr)
            return 1
        original_text = text

        sections = parse_sections(text)
        # Collect structured items per section; archive pointer is re-emitted at the end.
        structured_sections: list[dict[str, Any]] = []
        all_pointers: list[dict[str, Any]] = []
        absorbed_items: list[dict[str, Any]] = []
        unpinned_candidates: list[dict[str, Any]] = []
        pinned_items: list[dict[str, Any]] = []

        for sec_idx, section in enumerate(sections):
            sec_title = section["title"]
            sec_items: list[tuple[str, Any]] = []
            for line in section["lines"]:
                pointer = parse_pointer(line)
                if pointer is None:
                    if line.strip():
                        sec_items.append(("raw", line.rstrip()))
                    continue
                if store_relative(mdir, pointer["target"]) == "MEMORY-archive.md":
                    continue
                path = resolve_inside(mdir, pointer["target"])
                meta = frontmatter_meta(path) if path and path.is_file() else {}
                pointer["kind"] = (meta.get("type") or "").lower() or None
                pointer["pinned"] = is_pinned(mdir, pointer["target"])
                pointer["absorbed"] = has_valid_hub(mdir, meta)
                pointer["_sec"] = sec_idx
                pointer["_ord"] = len(all_pointers)
                all_pointers.append(pointer)
                sec_items.append(("pointer", pointer))
                if pointer["pinned"]:
                    pinned_items.append(pointer)
                elif pointer["absorbed"]:
                    absorbed_items.append(pointer)
                else:
                    unpinned_candidates.append(pointer)
            structured_sections.append({"title": sec_title, "items": sec_items})

        archive_count = 0
        try:
            archive_source = read_catalog(mdir, "MEMORY-archive.md")
            archive_count = sum(
                1
                for line in archive_source.splitlines()
                if re.match(r"^\s*[-*]\s+", line)
            )
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"cannot read {archive_file}: {exc}", file=sys.stderr)
            return 1

        def mtime(item: dict[str, Any]) -> float:
            path = resolve_inside(mdir, item["target"])
            try:
                return path.stat().st_mtime if path and path.is_file() else 0.0
            except OSError:
                return 0.0

        unpinned_candidates.sort(key=lambda item: (mtime(item), -item["_ord"]), reverse=True)

        def compose(hook_chars: int, kept_ids: set[int]) -> str:
            omitted_count = len(all_pointers) - len(kept_ids)
            total_archived = archive_count + omitted_count
            out_lines: list[str] = []
            for sec in structured_sections:
                sec_lines: list[str] = []
                for kind_tag, val in sec["items"]:
                    if kind_tag == "raw":
                        sec_lines.append(val)
                    elif val["_ord"] in kept_ids:
                        h_limit = MAX_HOOK_CHARS if val["pinned"] else hook_chars
                        sec_lines.append(render_pointer_relative(val, h_limit))
                if sec["title"]:
                    if sec_lines or sec["title"] == "## Project":
                        if out_lines and out_lines[-1] != "":
                            out_lines.append("")
                        out_lines.append(sec["title"])
                        out_lines.extend(sec_lines)
                else:
                    out_lines.extend(sec_lines)
            if total_archived > 0:
                if not any(line.strip() == "## Project" for line in out_lines):
                    if out_lines and out_lines[-1] != "":
                        out_lines.append("")
                    out_lines.append("## Project")
                out_lines.append(
                    f"- [Older project memories](MEMORY-archive.md) — "
                    f"{total_archived} entries moved out of the startup index"
                )
            return "\n".join(out_lines).rstrip() + "\n"

        pinned_ids = {item["_ord"] for item in pinned_items}
        base_text = compose(COMPACT_HOOK_CHARS, pinned_ids)
        if (
            len(base_text.splitlines()) > ENTRYPOINT_LINES
            or utf16_units(base_text) > target_units
        ):
            # Try shortening pinned hooks as a last resort before failing.
            fits_pinned = False
            for ph in (90, 70, 55, 40, 25):
                # Temporarily test tighter hooks for pinned too by computing inline
                test_lines = []
                for sec in structured_sections:
                    sl = []
                    for kt, val in sec["items"]:
                        if kt == "raw":
                            sl.append(val)
                        elif val["_ord"] in pinned_ids:
                            sl.append(render_pointer_relative(val, ph))
                    if sec["title"]:
                        if sl or sec["title"] == "## Project":
                            if test_lines and test_lines[-1] != "":
                                test_lines.append("")
                            test_lines.append(sec["title"])
                            test_lines.extend(sl)
                    else:
                        test_lines.extend(sl)
                test_text = "\n".join(test_lines).rstrip() + "\n"
                if len(test_text.splitlines()) <= ENTRYPOINT_LINES and utf16_units(test_text) <= target_units:
                    fits_pinned = True
                    break
            if not fits_pinned:
                print(
                    "cannot compact: pinned entries and free-text notes alone exceed the startup budget; "
                    "mark domain-specific notes `pinned: false` or `absorbed_into: <hub>.md`",
                    file=sys.stderr,
                )
                return 1

        chosen = None
        for hook_chars in (COMPACT_HOOK_CHARS, 70, 55, 40, 30, 20):
            kept_ids = set(pinned_ids)
            for candidate in unpinned_candidates:
                trial_ids = kept_ids | {candidate["_ord"]}
                candidate_text = compose(hook_chars, trial_ids)
                if (
                    len(candidate_text.splitlines()) <= ENTRYPOINT_LINES
                    and utf16_units(candidate_text) <= target_units
                ):
                    kept_ids = trial_ids
                else:
                    break
            candidate_text = compose(hook_chars, kept_ids)
            if (
                len(candidate_text.splitlines()) <= ENTRYPOINT_LINES
                and utf16_units(candidate_text) <= target_units
            ):
                chosen = (hook_chars, kept_ids, candidate_text)
                break

        if chosen is None:
            print("cannot compact: no entry subset fits the startup budget", file=sys.stderr)
            return 1

        hook_chars, kept_ids, new_text = chosen
        omitted_items = [item for item in all_pointers if item["_ord"] not in kept_ids]
        print(
            f"compact: keep {len(kept_ids)} entries ({len(pinned_ids)} pinned), "
            f"move {len(omitted_items)} to MEMORY-archive.md "
            f"({len(absorbed_items)} absorbed), hook_chars={hook_chars}, "
            f"index={len(new_text.splitlines())} lines / {utf16_units(new_text)} units "
            f"(target {target_units})"
        )
        if not write:
            print("dry run; pass --write to apply")
            return 0

        stamp = (
            time.strftime("%Y%m%d-%H%M%S")
            + f"-{os.getpid()}-{time.time_ns() % 1_000_000_000:09d}"
        )
        backup = mdir / f"MEMORY.md.bak.pre-compact-{stamp}"
        atomic_write(backup, original_text)
        archive_existed = archive_file.is_file()
        archive_original = ""
        archive_original_bytes = b""
        if archive_existed:
            try:
                read_catalog(mdir, "MEMORY-archive.md")
                archive_original_bytes = archive_file.read_bytes()
                archive_original = archive_original_bytes.decode("utf-8")
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                print(f"cannot read {archive_file}: {exc}", file=sys.stderr)
                return 1
            archive_backup = mdir / f"MEMORY-archive.md.bak.pre-compact-{stamp}"
            atomic_write_bytes(archive_backup, archive_original_bytes)

        try:
            archive_text = read_catalog(mdir, "MEMORY-archive.md")
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"cannot read {archive_file}: {exc}", file=sys.stderr)
            return 1
        existing_targets: set[str] = set()
        if archive_text:
            existing_targets = {
                store_relative(mdir, pointer["target"])
                for pointer in (parse_pointer(line) for line in archive_text.splitlines())
                if pointer is not None
            }
        else:
            archive_text = (
                "---\n"
                "name: memory-archive\n"
                "description: Older memories moved out of MEMORY.md to keep the startup index bounded\n"
                "metadata:\n"
                "  type: reference\n"
                "---\n\n"
                "# Memory archive\n\n"
                "Entries moved out of `MEMORY.md` to keep the startup index within "
                f"{ENTRYPOINT_LINES} lines / {ENTRYPOINT_UNITS} UTF-16 units. "
                "They remain searchable here.\n"
            )
        additions = [
            item["raw"]
            for item in omitted_items
            if store_relative(mdir, item["target"]) not in existing_targets
        ]

        def restore() -> None:
            atomic_write(index_file, original_text)
            if archive_existed:
                atomic_write_bytes(archive_file, archive_original_bytes)
            else:
                try:
                    archive_file.unlink()
                except FileNotFoundError:
                    pass

        try:
            if additions:
                archive_text = archive_text.rstrip() + "\n\n" + "\n".join(additions) + "\n"
                atomic_write(archive_file, archive_text)
            atomic_write(index_file, new_text)
            result = compute_health(root, mdir, new_text.encode("utf-8"), new_text)
            write_health(root, result)
        except Exception as exc:
            restore()
            print(f"compact failed during publication: {exc}; restored the previous catalogs", file=sys.stderr)
            return 1
        if not result["ok"]:
            restore()
            print("compact validation failed; restored the previous index and archive", file=sys.stderr)
            return 1
        print(f"wrote {index_file} (backup {backup})")
        return 0


def cold_store(root: Path, write: bool) -> int:
    """Move oldest archived project/reference files out of the 200-file scan.

    The pointer stays in MEMORY-archive.md; the body is renamed to `<name>.md.off`
    so the OpenCode plugin no longer counts or scans it. Search still reads it.
    """
    mdir = expected_memory_dir(root)
    archive_file = mdir / "MEMORY-archive.md"
    if not archive_file.is_file():
        print(f"cannot cold-store: {archive_file} does not exist", file=sys.stderr)
        return 1

    with Lock():
        try:
            archive_original = read_catalog(mdir, "MEMORY-archive.md")
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"cannot read {archive_file}: {exc}", file=sys.stderr)
            return 1

        hot: list[Path] = []
        if mdir.is_dir():
            for path in mdir.rglob("*.md"):
                if path.name in {"MEMORY.md", "MEMORY-archive.md"}:
                    continue
                if path.is_symlink() or not path.is_file():
                    continue
                hot.append(path)
        scan_total = len(hot) + 1
        if scan_total <= MAX_MEMORY_FILES:
            print(
                f"cold: {scan_total} files fit the {MAX_MEMORY_FILES}-file scan; "
                "nothing to do"
            )
            return 0
        need = scan_total - MAX_MEMORY_FILES

        archive_lines = archive_original.splitlines()
        candidates: list[tuple[float, int, dict, str, Path]] = []
        for line_index, line in enumerate(archive_lines):
            pointer = parse_pointer(line)
            if pointer is None:
                continue
            target = store_relative(mdir, pointer["target"])
            path = resolve_inside(mdir, target)
            if path is None or not path.is_file():
                continue
            if not is_cold_eligible(mdir, target):
                continue
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            candidates.append((mtime, line_index, pointer, target, path))
        candidates.sort(key=lambda item: (item[0], -item[1]))

        selected: list[tuple[float, int, dict, str, Path]] = []
        used_targets: set[str] = set()
        for item in candidates:
            _mtime, _line_index, _pointer, target, _path = item
            if target in used_targets:
                continue
            cold_target = target + ".off"
            cold_path = resolve_inside(mdir, cold_target)
            if cold_path is None or cold_path.exists():
                continue
            selected.append(item)
            used_targets.add(target)
            if len(selected) >= need:
                break
        if len(selected) < need:
            print(
                f"cold: need {need} files but only {len(selected)} eligible "
                "project/reference entries were found in MEMORY-archive.md",
                file=sys.stderr,
            )
            return 1

        print(
            f"cold: {scan_total} scanned files, limit {MAX_MEMORY_FILES}, "
            f"move {len(selected)} oldest project/reference files"
        )
        for _mtime, _line_index, _pointer, target, _path in selected[:10]:
            print(f"  {target} -> {target}.off")
        if len(selected) > 10:
            print(f"  ... and {len(selected) - 10} more")
        if not write:
            print("dry run; pass --write to apply")
            return 0

        stamp = (
            time.strftime("%Y%m%d-%H%M%S")
            + f"-{os.getpid()}-{time.time_ns() % 1_000_000_000:09d}"
        )
        backup = mdir / f"MEMORY-archive.md.bak.pre-cold-{stamp}"
        atomic_write(backup, archive_original)

        replacement: dict[int, str] = {}
        for _mtime, line_index, pointer, target, _path in selected:
            hook = pointer["hook"]
            suffix = f" — {hook}" if hook else ""
            replacement[line_index] = (
                f"- {pointer['title']}{suffix} (cold: `{target}.off`)"
            )
        new_lines = [
            replacement.get(index, line) for index, line in enumerate(archive_lines)
        ]
        new_archive = "\n".join(new_lines)
        if archive_original.endswith("\n"):
            new_archive += "\n"

        renamed: list[tuple[Path, Path]] = []
        try:
            for _mtime, _line_index, _pointer, target, path in selected:
                cold_path = resolve_inside(mdir, target + ".off")
                if cold_path is None:
                    raise RuntimeError(f"cold path resolves outside the store: {target}")
                os.replace(path, cold_path)
                renamed.append((path, cold_path))
            atomic_write(archive_file, new_archive)
            data, text, error = read_index(root)
            if error:
                raise RuntimeError(error)
            result = compute_health(root, mdir, data or b"", text or "")
            write_health(root, result)
            if not result["ok"] or result["files"]["over_limit"]:
                raise RuntimeError("health validation failed after cold storage")
        except Exception as exc:
            for old_path, cold_path in reversed(renamed):
                try:
                    os.replace(cold_path, old_path)
                except OSError:
                    pass
            atomic_write(archive_file, archive_original)
            print(
                f"cold failed during publication: {exc}; restored the archive and files",
                file=sys.stderr,
            )
            return 1

        print(
            f"wrote {archive_file} (backup {backup}); "
            f"{len(selected)} bodies renamed to .md.off"
        )
        return 0


REMOVAL_HINT_RE = re.compile(
    r"(?i)\b(removed|deleted|deprecated|retired|replaced|dropped|migrated away)\b|"
    r"已删除|已移除|删除了|下线|弃用|移除"
)
PATH_LOCATOR_RE = re.compile(r"(?:::.*|:[A-Za-z0-9_./-]+|#L\d+(?:-L?\d+)?)$")
BODY_UPDATE_HEADING_RE = re.compile(r"^##\s+.*\b(20\d{2}-\d{2}-\d{2})\b.*update", re.I | re.M)


def _strip_path_locator(ref: str) -> str:
    return PATH_LOCATOR_RE.sub("", ref).rstrip("/")


def analyze_store_static(
    root: Path,
    *,
    days: int = 90,
    include_cold: bool = False,
) -> dict[str, Any]:
    """Structured read-only static diagnostics across memory topics and catalogs."""
    mdir = expected_memory_dir(root)
    data, text, error = read_index(root)
    if error:
        return {"ok": False, "error": error, "project": str(root), "store": str(mdir)}
    health = compute_health(root, mdir, data or b"", text or "")

    def topic_date(path: Path, meta: dict[str, Any]) -> datetime.date:
        raw = str(meta.get("modified") or "")
        match = re.match(r"(\d{4}-\d{2}-\d{2})", raw)
        if match:
            try:
                return datetime.date.fromisoformat(match.group(1))
            except ValueError:
                pass
        try:
            return datetime.date.fromtimestamp(path.stat().st_mtime)
        except OSError:
            return datetime.date.today()

    cutoff = datetime.date.today() - datetime.timedelta(days=days)
    stale_terms = re.compile(
        r"(?i)\b(current|currently|latest|today|now|as of|this week|this month|"
        r"pending|todo)\b|当前|目前|现在|本周|本月|最新|待定"
    )
    ref_prefixes = (
        "src/",
        "lib/",
        "packages/",
        "apps/",
        "scripts/",
        "docs/",
        "tests/",
        "labs/",
        "analysis/",
        ".claude/",
    )

    globs = ["*.md", "*.md.off"] if include_cold else ["*.md"]
    topics: list[tuple[Path, str, dict[str, Any], str, str, datetime.date]] = []
    if mdir.is_dir():
        paths: list[Path] = []
        for pat in globs:
            paths.extend(mdir.rglob(pat))
        for path in sorted(set(paths)):
            if path.name in {"MEMORY.md", "MEMORY-archive.md"}:
                continue
            if path.is_symlink() or not path.is_file():
                continue
            try:
                full = read_topic(path)
            except (OSError, UnicodeDecodeError):
                continue
            parts = split_frontmatter(full)
            body = parts[1] if parts is not None else full
            meta = frontmatter_meta(path)
            try:
                relative = os.path.normpath(str(path.relative_to(mdir)))
            except ValueError:
                continue
            topics.append((path, relative, meta, full, body, topic_date(path, meta)))

    stale: list[dict[str, str]] = []
    broken: list[dict[str, str]] = []
    historical_removal_refs: list[dict[str, str]] = []
    missing_source: list[str] = []
    summary_drift: list[dict[str, str]] = []
    prefix_counter: Counter[str] = Counter()

    for path, relative, meta, full, body, date in topics:
        stem = Path(relative[:-4] if relative.endswith(".off") else relative).stem
        tokens = re.split(r"[-_]", stem)
        if len(tokens) >= 2:
            domain = tokens[1] if tokens[0] in {"project", "feedback", "user", "reference"} else tokens[0]
            if len(domain) >= 3:
                prefix_counter[domain.lower()] += 1

        if date < cutoff:
            match = stale_terms.search(body)
            if match:
                stale.append({"file": relative, "modified": date.isoformat(), "term": match.group(0)})

        is_removal_note = bool(
            REMOVAL_HINT_RE.search(relative)
            or REMOVAL_HINT_RE.search(str(meta.get("name") or ""))
            or REMOVAL_HINT_RE.search(str(meta.get("description") or ""))
        )
        for raw_ref in re.findall(r"`([^`\n]{3,200})`", body):
            ref = raw_ref.strip().rstrip(".,;:)")
            if not ref.startswith(ref_prefixes) or "://" in ref:
                continue
            if any(char in ref for char in "*<>$ "):
                continue
            base_ref = _strip_path_locator(ref)
            if not base_ref or (root / base_ref).exists():
                continue
            entry = {"file": relative, "ref": ref, "base_path": base_ref}
            if is_removal_note:
                historical_removal_refs.append(entry)
            else:
                broken.append(entry)

        if (meta.get("type") or "").lower() in {"feedback", "user"}:
            has_provenance = bool(
                meta.get("source")
                or meta.get("originSessionId")
                or re.search(r"^\s*originSessionId:\s*\S+", full, re.M)
                or re.search(r"https?://", full)
            )
            if not has_provenance:
                missing_source.append(relative)

        # Detect notes whose body has dated "## YYYY-MM-DD update" later than description date.
        desc = str(meta.get("description") or "")
        desc_dates = re.findall(r"\b(20\d{2}-\d{2}-\d{2})\b", desc)
        body_updates = BODY_UPDATE_HEADING_RE.findall(body)
        if desc_dates and body_updates and max(body_updates) > max(desc_dates):
            summary_drift.append(
                {
                    "file": relative,
                    "description_date": max(desc_dates),
                    "latest_body_update": max(body_updates),
                }
            )

    stale.sort(key=lambda x: (x["modified"], x["file"]))
    broken = list({(x["file"], x["ref"]): x for x in broken}.values())
    broken.sort(key=lambda x: (x["file"], x["ref"]))
    historical_removal_refs = list({(x["file"], x["ref"]): x for x in historical_removal_refs}.values())
    historical_removal_refs.sort(key=lambda x: (x["file"], x["ref"]))
    missing_source.sort()
    summary_drift.sort(key=lambda x: x["file"])
    domain_clusters = [
        {"domain": dom, "count": cnt}
        for dom, cnt in prefix_counter.most_common(12)
        if cnt >= 4
    ]

    return {
        "ok": True,
        "project": str(root),
        "store": str(mdir),
        "checked_at": health.get("checked_at", ""),
        "health_ok": bool(health.get("ok")),
        "warnings": health.get("warnings", []),
        "index": health.get("index", {}),
        "files": health.get("files", {}),
        "security": health.get("security", []),
        "stale": stale,
        "broken_refs": broken,
        "historical_removal_refs": historical_removal_refs,
        "missing_source": missing_source,
        "summary_drift": summary_drift,
        "domain_clusters": domain_clusters,
        "include_cold": include_cold,
        "days": days,
    }


def dream_report(
    root: Path,
    days: int,
    limit: int,
    *,
    include_cold: bool = False,
    as_json: bool = False,
) -> int:
    """Read-only offline review: print stale candidates, broken refs, provenance, startup bloat."""
    report = analyze_store_static(root, days=days, include_cold=include_cold)
    if not report.get("ok"):
        print(report.get("error") or "dream report failed", file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    idx = report.get("index", {})
    files = report.get("files", {})
    stale = report["stale"]
    broken = report["broken_refs"]
    removed_refs = report["historical_removal_refs"]
    missing_source = report["missing_source"]
    summary_drift = report["summary_drift"]
    clusters = report["domain_clusters"]

    print("# Memory dream")
    print(f"\nProject: {report['project']}")
    print(f"Store: {report['store']}")
    print(f"Checked: {report['checked_at']}")
    print(f"Health: {'ok' if report['health_ok'] else 'issues'}")
    print(
        f"Index: {idx.get('lines', 0)} lines / {idx.get('utf16_units', 0)} UTF-16 units / "
        f"{idx.get('bytes', 0)} UTF-8 bytes "
        f"(pinned: {idx.get('pinned_entries', 0)} entries, {idx.get('pinned_units', 0)} units)"
    )
    for warning in report.get("warnings", []):
        print(f"- {warning}")

    print(f"\n## Date-sensitive candidates older than {days} days ({len(stale)})")
    print("Age plus wording is a prompt for review, not proof that the rule is wrong.")
    for item in stale[:limit]:
        print(f"- [ ] {item['file']} — modified {item['modified']}, term `{item['term']}`")
    if len(stale) > limit:
        print(f"- ... and {len(stale) - limit} more")

    print(f"\n## Unresolved local references ({len(broken)})")
    print("Checked under the project root only (locators stripped); historical removal notes listed separately.")
    for item in broken[:limit]:
        print(f"- [ ] {item['file']} — `{item['ref']}`")
    if len(broken) > limit:
        print(f"- ... and {len(broken) - limit} more")

    if removed_refs:
        print(f"\n## Historical removal references ({len(removed_refs)})")
        for item in removed_refs[:limit]:
            print(f"- [i] {item['file']} — `{item['ref']}` (removal documented)")

    print(f"\n## Feedback/user notes without provenance ({len(missing_source)})")
    for relative in missing_source[:limit]:
        print(f"- [ ] {relative}")
    if len(missing_source) > limit:
        print(f"- ... and {len(missing_source) - limit} more")

    if summary_drift:
        print(f"\n## Summary vs body update drift ({len(summary_drift)})")
        for item in summary_drift[:limit]:
            print(
                f"- [ ] {item['file']} — description dated {item['description_date']}, "
                f"body updated {item['latest_body_update']}"
            )

    if clusters:
        print(f"\n## Large topic clusters (>=4 files)")
        for item in clusters[:limit]:
            print(f"- {item['domain']}: {item['count']} topics (candidate for domain hub)")

    cold_count = files.get("cold", 0)
    cold_unlisted = files.get("cold_unlisted", [])
    cold_collisions = files.get("cold_collisions", [])
    print(
        f"\n## Cold storage ({cold_count} files, {len(cold_unlisted)} unlisted, "
        f"{len(cold_collisions)} hot/cold collisions)"
    )
    print("Cold bodies are searchable by `agent-memory search`; the plugin does not scan them.")
    for relative in cold_unlisted[:limit]:
        print(f"- [ ] {relative} missing from MEMORY-archive.md")
    for relative in cold_collisions[:limit]:
        print(f"- [ ] {relative} exists in both hot .md and cold .md.off")

    print("\nDream is read-only; resolve contradictions and expiry against live sources.")
    return 0
