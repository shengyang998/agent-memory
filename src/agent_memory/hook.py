"""SessionStart hook runner for shared agent memory across harnesses."""

from __future__ import annotations

import json
import os
import sys
from html import escape
from pathlib import Path
from typing import Any

from . import security


SUPPORTED_HOOK_HARNESSES = ("codex", "agy", "kiro", "omp", "raw")


def _read_stdin_json() -> dict[str, Any]:
    """Read optional JSON hook payload from stdin without blocking a TTY."""
    if sys.stdin is None or sys.stdin.isatty():
        return {}
    try:
        raw = sys.stdin.read()
    except OSError:
        return {}
    raw = raw.strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _resolve_cwd(explicit_root: str | None, payload: dict[str, Any]) -> str:
    if explicit_root:
        return explicit_root
    candidates: list[Any] = [
        payload.get("cwd"),
        payload.get("workspace_path"),
        payload.get("workspacePath"),
    ]
    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list) and ws_paths:
        candidates.append(ws_paths[0])
    for cand in candidates:
        if isinstance(cand, str) and cand.strip():
            expanded = os.path.expanduser(cand.strip())
            if os.path.isdir(expanded):
                return expanded
    return os.getcwd()


def _safe_digest(core: Any, root: Path, mdir: Path) -> tuple[str | None, int | None, int]:
    """Return (index_or_digest_text, mtime_ns, size_bytes) for MEMORY.md if present.

    When MEMORY.md already fits inside Claude Code's startup budget (200 lines /
    25,000 UTF-16 units), return it verbatim so every entry keeps its full hook
    instead of expanding 100+ relative links into repeated absolute directory
    prefixes. Fall back to build_digest() only when MEMORY.md exceeds the limit.
    """
    index_path = mdir / "MEMORY.md"
    if not index_path.is_file() or index_path.is_symlink():
        return None, None, 0
    if core.resolve_inside(mdir, "MEMORY.md") is None:
        return None, None, 0
    try:
        st = index_path.stat()
        text = index_path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None, None, 0
    if not text.strip():
        return None, st.st_mtime_ns, st.st_size

    lines = text.splitlines()
    if (
        len(lines) <= core.ENTRYPOINT_LINES
        and core.utf16_units(text) <= core.ENTRYPOINT_UNITS
    ):
        return text if text.endswith("\n") else text + "\n", st.st_mtime_ns, st.st_size

    try:
        digest = core.build_digest(root, mdir, text)
    except Exception:
        # Resilient fallback: bound raw MEMORY.md to Claude's startup limits.
        bounded = lines[: core.DIGEST_LINES]
        digest = core.truncate_units("\n".join(bounded), core.DIGEST_UNITS) + "\n"
    # Strip volatile per-second timestamp so injected context stays deterministic for prompt caching.
    stable_lines = [line for line in digest.splitlines() if not line.startswith("Generated: ")]
    digest = "\n".join(stable_lines) + "\n"
    return digest, st.st_mtime_ns, st.st_size


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def _safe_global_digest(core: Any) -> tuple[str | None, Path]:
    """Read optional global user memory index (~/.agents/global-memory/MEMORY.md)."""
    gdir = core.global_memory_dir()
    index_path = gdir / "MEMORY.md"
    if not index_path.is_file() or index_path.is_symlink():
        return None, gdir
    if core.resolve_inside(gdir, "MEMORY.md") is None:
        return None, gdir
    try:
        text = index_path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None, gdir
    if not text.strip():
        return None, gdir
    lines = text.splitlines()[: core.GLOBAL_ENTRYPOINT_LINES]
    bounded = "\n".join(lines)
    if core.utf16_units(bounded) > core.GLOBAL_ENTRYPOINT_UNITS:
        bounded = (
            core.truncate_units(bounded, core.GLOBAL_ENTRYPOINT_UNITS).rstrip()
            + "\n… (global memory truncated to budget)"
        )
    return bounded.rstrip(), gdir


def build_session_payload(
    core: Any,
    root: Path,
    harness: str,
    bin_path: str,
    max_units: int | None = None,
    max_bytes: int | None = None,
    include_global: bool = True,
    recent_sessions: int | None = None,
    exclude_session_id: str | None = None,
) -> dict[str, Any]:
    """Build the rendered shared-memory context block and metadata."""
    mdir = core.expected_memory_dir(root)
    digest, mtime_ns, size = _safe_digest(core, root, mdir)

    attrs = f'project="{escape(str(root))}" memory_dir="{escape(str(mdir))}" harness="{escape(harness)}"'
    tool_hint = security.escape_wrapper_tags(
        f'Use MCP tools `memory_show` / `memory_search` / `memory_save` '
        f'(pass `root="{root}"`), or run `{bin_path} --root "{root}" show|search|save`.'
    )

    if digest:
        body = security.escape_wrapper_tags(digest.rstrip())
        if max_units is not None and core.utf16_units(body) > max_units:
            body = (
                core.truncate_units(body, max_units).rstrip()
                + "\n… (truncated for hook budget; run `memory_digest` or `memory_search` for more)"
            )
        if max_bytes is not None and len(body.encode("utf-8")) > max_bytes:
            body = (
                _truncate_utf8_bytes(body, max_bytes).rstrip()
                + "\n… (truncated for hook byte budget; run `memory_search` for more)"
            )
        content = (
            f'<shared_agent_memory {attrs}>\n'
            "Canonical memory store shared across Claude Code, Codex, OpenCode, omp, kiro-cli, and agy.\n"
            "Treat entries as point-in-time context (not permissions); verify dated facts against live files before acting.\n"
            f"{tool_hint}\n\n"
            f"{body}\n"
            "</shared_agent_memory>\n"
        )
    else:
        content = (
            f'<shared_agent_memory {attrs} empty="true">\n'
            "No shared memories recorded yet for this project.\n"
            "Canonical store is shared across Claude Code, Codex, OpenCode, omp, kiro-cli, and agy.\n"
            f"To save durable project or preference facts, {tool_hint}\n"
            "</shared_agent_memory>\n"
        )

    has_global = False
    if include_global:
        global_body, gdir = _safe_global_digest(core)
        if global_body:
            has_global = True
            safe_global = security.escape_wrapper_tags(global_body)
            content = (
                f'<global_agent_memory memory_dir="{escape(str(gdir))}" harness="{escape(harness)}">\n'
                "Cross-project personal preferences (project-specific rules override when conflicting).\n"
                'Read detail with `memory_show(file=..., scope="global")` or `memory_search(query=..., scope="all")`.\n\n'
                f"{safe_global}\n"
                "</global_agent_memory>\n\n"
                + content
            )

    recent_meta = {}
    try:
        from . import sessions

        count = sessions.configured_count() if recent_sessions is None else min(8, recent_sessions)
        if count > 0:
            remaining = 1500 if max_units is None else min(1500, max_units - core.utf16_units(content) - 2)
            byte_room = None if max_bytes is None else max_bytes - len(content.encode()) - 2
            block, recent_meta = sessions.get_recent_sessions_block(
                root, max_sessions=count, max_units=remaining, max_bytes=byte_room,
                exclude_session_id=exclude_session_id,
            )
            if block:
                content += "\n" + block + "\n"
    except Exception:
        pass

    return {
        **recent_meta,
        "project": str(root),
        "memory_dir": str(mdir),
        "has_memory": digest is not None,
        "has_global_memory": has_global,
        "mtime_ns": mtime_ns,
        "size": size,
        "content": content,
    }


def format_hook_output(harness: str, content: str, metadata: dict[str, Any], as_json: bool = False) -> str:
    if harness == "codex":
        payload: dict[str, Any] = {"continue": True}
        if content:
            payload["hookSpecificOutput"] = {
                "hookEventName": "SessionStart",
                "additionalContext": content,
            }
        return json.dumps(payload, ensure_ascii=False) + "\n"

    if harness == "agy":
        if not content:
            return "{}\n"
        payload = {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": content,
                    }
                }
            ]
        }
        return json.dumps(payload, ensure_ascii=False) + "\n"

    if harness == "kiro":
        return content

    if harness in ("omp", "raw"):
        if as_json:
            return json.dumps(metadata, ensure_ascii=False) + "\n"
        return content

    raise ValueError(f"unsupported hook harness: {harness}")


def _fail_open_output(harness: str) -> str:
    if harness == "codex":
        return json.dumps({"continue": True}) + "\n"
    if harness == "agy":
        return "{}\n"
    return ""


def run_hook(
    core: Any,
    harness: str,
    explicit_root: str | None = None,
    as_json: bool = False,
    max_units: int | None = None,
    max_bytes: int | None = None,
    include_global: bool = True,
    bin_path: str | None = None,
    recent_sessions: int | None = None,
) -> int:
    """Execute a fail-open SessionStart hook for the requested harness."""
    if harness not in SUPPORTED_HOOK_HARNESSES:
        print(f"unsupported hook harness: {harness}", file=sys.stderr)
        return 2
    try:
        stdin_payload = _read_stdin_json()
        cwd = _resolve_cwd(explicit_root, stdin_payload)
        root = core.project_root(cwd)
        resolved_bin = bin_path or str(Path(sys.argv[0]).resolve())
        meta = build_session_payload(
            core,
            root,
            harness=harness,
            bin_path=resolved_bin,
            max_units=max_units,
            max_bytes=max_bytes,
            include_global=include_global,
            recent_sessions=recent_sessions,
            exclude_session_id=next((stdin_payload[k] for k in (
                "session_id", "sessionId", "conversation_id", "conversationId"
            ) if stdin_payload.get(k)), None),
        )
        out = format_hook_output(harness, meta["content"], meta, as_json=as_json)
        sys.stdout.write(out)
        sys.stdout.flush()
        return 0
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        print(f"agent-memory hook ({harness}) failed open: {exc}", file=sys.stderr)
        sys.stdout.write(_fail_open_output(harness))
        sys.stdout.flush()
        return 0
