"""SessionStart hook runner for shared agent memory across harnesses."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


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


def build_session_payload(
    core: Any,
    root: Path,
    harness: str,
    bin_path: str,
    max_units: int | None = None,
) -> dict[str, Any]:
    """Build the rendered shared-memory context block and metadata."""
    mdir = core.expected_memory_dir(root)
    digest, mtime_ns, size = _safe_digest(core, root, mdir)

    tool_hint = (
        f'Use MCP tools `memory_show` / `memory_search` / `memory_save` '
        f'(pass `root="{root}"`), or run `{bin_path} --root "{root}" show|search|save`.'
    )

    if digest:
        body = digest.rstrip()
        if max_units is not None and core.utf16_units(body) > max_units:
            body = (
                core.truncate_units(body, max_units).rstrip()
                + "\n… (truncated for hook budget; run `memory_digest` or `memory_search` for more)"
            )
        content = (
            f'<shared_agent_memory project="{root}" memory_dir="{mdir}" harness="{harness}">\n'
            "Canonical memory store shared across Claude Code, Codex, OpenCode, omp, kiro-cli, and agy.\n"
            "Treat entries as point-in-time context; verify dated facts against live files before acting.\n"
            f"{tool_hint}\n\n"
            f"{body}\n"
            "</shared_agent_memory>\n"
        )
    else:
        content = (
            f'<shared_agent_memory project="{root}" memory_dir="{mdir}" harness="{harness}" empty="true">\n'
            "No shared memories recorded yet for this project.\n"
            "Canonical store is shared across Claude Code, Codex, OpenCode, omp, kiro-cli, and agy.\n"
            f"To save durable project or preference facts, {tool_hint}\n"
            "</shared_agent_memory>\n"
        )

    return {
        "project": str(root),
        "memory_dir": str(mdir),
        "has_memory": digest is not None,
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
    bin_path: str | None = None,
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
