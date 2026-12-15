"""Read-only cross-harness transcript adapters for targeted verification and incremental capture.

Supports all 6 harnesses using Python stdlib only (JSON/JSONL + read-only SQLite):
  - claude:   ~/.claude/projects/<sanitized-root>/*.jsonl
  - codex:    ~/.codex/sessions/**/rollout-*.jsonl
  - opencode: ~/.local/share/opencode/opencode.db (SQLite read-only URI)
  - omp:      ~/.omp/agent/sessions/<project>/*.jsonl
  - kiro:     ~/.kiro/sessions/<hash>/sess_*/{session.json,messages.jsonl}
  - agy:      ~/.gemini/antigravity-cli/brain/<id>/.system_generated/logs/transcript.jsonl

All adapters:
  - filter strictly to the target canonical git project root,
  - separate `user`, `assistant`, and `tool` turns (tool output marked untrusted),
  - strip injected `<shared_agent_memory>` / `<global_agent_memory>` blocks to avoid echo loops.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import core, security

ALL_TRANSCRIPT_HARNESSES = ("claude", "codex", "opencode", "omp", "kiro", "agy")
MEMORY_SAVE_HINT_RE = re.compile(r"\b(?:memory_save|agent-memory\s+save)\b")


@dataclass
class SessionRef:
    harness: str
    session_id: str
    path: str
    mtime: float
    project_match: bool = True


@dataclass
class Turn:
    index: int
    role: str  # "user" | "assistant" | "tool"
    text: str
    timestamp: str = ""
    called_memory_save: bool = False


def _same_project(candidate_cwd: str | None, root: Path) -> bool:
    if not candidate_cwd or not isinstance(candidate_cwd, str):
        return False
    cand = os.path.normpath(os.path.abspath(os.path.expanduser(candidate_cwd)))
    target = os.path.normpath(os.path.abspath(str(root)))
    if os.path.isdir(cand):
        try:
            return core.project_root(cand) == root
        except (OSError, SystemExit):
            return False
    return cand == target


def _extract_text_blocks(content: Any) -> tuple[str, bool]:
    """Flatten string or Anthropic/OpenAI content block arrays; detect actual memory_save tool calls."""
    if isinstance(content, str):
        cleaned = security.strip_injected_memory_blocks(content).strip()
        return cleaned, False
    if isinstance(content, list):
        parts: list[str] = []
        saved = False
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                btype = str(item.get("type") or "")
                if btype in {"tool_use", "toolCall", "function_call"}:
                    tname = str(item.get("name") or "")
                    if "memory_save" in tname:
                        saved = True
                    continue
                if btype in {"tool_result", "toolResult", "thinking", "reasoning"}:
                    continue
                txt = item.get("text") or item.get("input_text") or item.get("output_text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
        joined = security.strip_injected_memory_blocks("\n".join(parts)).strip()
        return joined, saved
    if isinstance(content, dict):
        txt = content.get("text") or content.get("content")
        if isinstance(txt, str):
            return _extract_text_blocks(txt)
    return "", False


def _read_jsonl_safe(path: Path, max_lines: int = 20_000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                if idx >= max_lines:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return rows


# ----------------------------------------------------------- per-harness discovery


def _list_claude_sessions(root: Path, since_ts: float) -> list[SessionRef]:
    proj_dir = core.claude_config_dir() / "projects" / core.sanitize_path(str(root))
    if not proj_dir.is_dir():
        return []
    out: list[SessionRef] = []
    for path in proj_dir.glob("*.jsonl"):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            mt = path.stat().st_mtime
        except OSError:
            continue
        if mt < since_ts:
            continue
        out.append(SessionRef("claude", path.stem, str(path), mt))
    return out


def _codex_session_meta(path: Path) -> tuple[str | None, str | None, list[str]]:
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                if i >= 20:
                    break
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict) and obj.get("type") == "session_meta":
                    payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}
                    sid = str(payload.get("session_id") or payload.get("id") or path.stem)
                    cwd = payload.get("cwd") if isinstance(payload.get("cwd"), str) else None
                    roots = [
                        r for r in (payload.get("runtime_workspace_roots") or []) if isinstance(r, str)
                    ]
                    return sid, cwd, roots
    except OSError:
        pass
    return None, None, []


def _list_codex_sessions(root: Path, since_ts: float, home: Path) -> list[SessionRef]:
    base = home / ".codex" / "sessions"
    if not base.is_dir():
        return []
    candidates: list[tuple[float, Path]] = []
    for path in base.rglob("*.jsonl"):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            mt = path.stat().st_mtime
        except OSError:
            continue
        if mt >= since_ts:
            candidates.append((mt, path))
    candidates.sort(reverse=True)
    out: list[SessionRef] = []
    for mt, path in candidates[:80]:
        sid, cwd, roots = _codex_session_meta(path)
        if _same_project(cwd, root) or any(_same_project(r, root) for r in roots):
            out.append(SessionRef("codex", sid or path.stem, str(path), mt))
    return out


def _list_omp_sessions(root: Path, since_ts: float, home: Path) -> list[SessionRef]:
    base = home / ".omp" / "agent" / "sessions"
    if not base.is_dir():
        return []
    out: list[SessionRef] = []
    for path in base.rglob("*.jsonl"):
        if not path.is_file() or path.is_symlink() or path.name.startswith("."):
            continue
        try:
            mt = path.stat().st_mtime
        except OSError:
            continue
        if mt < since_ts:
            continue
        try:
            with path.open(encoding="utf-8", errors="replace") as fh:
                first = json.loads(fh.readline() or "{}")
        except (OSError, ValueError):
            continue
        if isinstance(first, dict) and first.get("type") == "session":
            if _same_project(first.get("cwd"), root):
                sid = str(first.get("id") or path.stem)
                out.append(SessionRef("omp", sid, str(path), mt))
    return out


def _list_kiro_sessions(root: Path, since_ts: float, home: Path) -> list[SessionRef]:
    base = home / ".kiro" / "sessions"
    if not base.is_dir():
        return []
    out: list[SessionRef] = []
    for sjson in base.rglob("session.json"):
        if not sjson.is_file() or sjson.is_symlink():
            continue
        mfile = sjson.parent / "messages.jsonl"
        if not mfile.is_file():
            continue
        try:
            mt = mfile.stat().st_mtime
        except OSError:
            continue
        if mt < since_ts:
            continue
        try:
            meta = json.loads(sjson.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict):
            continue
        paths = [
            p
            for key in ("workspacePaths", "rootPaths")
            for p in (meta.get(key) or [])
            if isinstance(p, str)
        ]
        if any(_same_project(p, root) for p in paths):
            sid = str(meta.get("id") or sjson.parent.name)
            out.append(SessionRef("kiro", sid, str(mfile), mt))
    return out


_AGY_HOOK_PROJ_RE = re.compile(r'<shared_agent_memory\b[^>]*\bproject="([^"]+)"')
_AGY_WORKSPACE_LINE_RE = re.compile(r"(?m)^(?:Workspace|Command Working Directory):\s*(.+?)\s*$")


def _agy_matches_project(transcript_path: Path, root: Path) -> bool:
    """Match AGY transcripts ONLY via structured workspace/hook metadata, never user prose."""
    try:
        with transcript_path.open(encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                if idx >= 15:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                # Explicit JSON workspace fields if present
                for key in ("cwd", "workspace", "workspace_root", "project"):
                    val = obj.get(key)
                    if isinstance(val, str) and _same_project(val, root):
                        return True
                for key in ("workspacePaths", "workspaces"):
                    vals = obj.get(key)
                    if isinstance(vals, list) and any(
                        isinstance(v, str) and _same_project(v, root) for v in vals
                    ):
                        return True
                # Only inspect SYSTEM_MESSAGE / SYSTEM_SDK records for injected hook/workspace headers
                if obj.get("type") == "SYSTEM_MESSAGE" or obj.get("source") == "SYSTEM_SDK":
                    content = obj.get("content")
                    if isinstance(content, str):
                        for m in _AGY_HOOK_PROJ_RE.finditer(content):
                            if _same_project(m.group(1), root):
                                return True
                        for m in _AGY_WORKSPACE_LINE_RE.finditer(content):
                            if _same_project(m.group(1), root):
                                return True
    except OSError:
        return False
    return False


def _list_agy_sessions(root: Path, since_ts: float, home: Path) -> list[SessionRef]:
    base = home / ".gemini" / "antigravity-cli" / "brain"
    if not base.is_dir():
        return []
    candidates: list[tuple[float, Path, str]] = []
    for conv_dir in base.iterdir():
        if not conv_dir.is_dir():
            continue
        tfile = conv_dir / ".system_generated" / "logs" / "transcript.jsonl"
        if not tfile.is_file() or tfile.is_symlink():
            continue
        try:
            mt = tfile.stat().st_mtime
        except OSError:
            continue
        if mt >= since_ts:
            candidates.append((mt, tfile, conv_dir.name))
    candidates.sort(reverse=True)
    out: list[SessionRef] = []
    for mt, tfile, conv_id in candidates[:60]:
        if _agy_matches_project(tfile, root):
            out.append(SessionRef("agy", conv_id, str(tfile), mt))
    return out


def _list_opencode_sessions(root: Path, since_ts: float, home: Path) -> list[SessionRef]:
    db_path = home / ".local" / "share" / "opencode" / "opencode.db"
    if not db_path.is_file():
        return []
    out: list[SessionRef] = []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        try:
            rows = conn.execute(
                "SELECT id, directory, path, time_updated FROM session "
                "WHERE time_updated >= ? ORDER BY time_updated DESC LIMIT 80",
                (int(since_ts * 1000),),
            ).fetchall()
            for sid, directory, spath, updated_ms in rows:
                if _same_project(directory, root) or _same_project(spath, root):
                    mt = (updated_ms / 1000.0) if isinstance(updated_ms, (int, float)) else 0.0
                    out.append(SessionRef("opencode", str(sid), f"{db_path}::{sid}", mt))
        finally:
            conn.close()
    except sqlite3.Error:
        return []
    return out


def list_recent_sessions(
    root: Path,
    *,
    harnesses: list[str] | None = None,
    since_hours: float = 168.0,
    limit: int = 20,
    home: Path | None = None,
) -> list[SessionRef]:
    """Discover recent project-scoped sessions across requested harnesses."""
    resolved_home = home or Path.home()
    selected = harnesses or list(ALL_TRANSCRIPT_HARNESSES)
    since_ts = max(0.0, time.time() - since_hours * 3600.0)

    sessions: list[SessionRef] = []
    if "claude" in selected:
        sessions.extend(_list_claude_sessions(root, since_ts))
    if "codex" in selected:
        sessions.extend(_list_codex_sessions(root, since_ts, resolved_home))
    if "omp" in selected:
        sessions.extend(_list_omp_sessions(root, since_ts, resolved_home))
    if "kiro" in selected:
        sessions.extend(_list_kiro_sessions(root, since_ts, resolved_home))
    if "agy" in selected:
        sessions.extend(_list_agy_sessions(root, since_ts, resolved_home))
    if "opencode" in selected:
        sessions.extend(_list_opencode_sessions(root, since_ts, resolved_home))

    sessions.sort(key=lambda s: s.mtime, reverse=True)
    return sessions[:limit]


# ----------------------------------------------------------- per-harness turn readers


def _read_claude_turns(path: Path) -> list[Turn]:
    turns: list[Turn] = []
    for row in _read_jsonl_safe(path):
        rtype = row.get("type")
        if rtype not in {"user", "assistant"}:
            continue
        if row.get("isSidechain"):
            continue
        msg = row.get("message") if isinstance(row.get("message"), dict) else {}
        text, saved = _extract_text_blocks(msg.get("content") if msg else row.get("content"))
        if text or saved:
            turns.append(Turn(len(turns), rtype, text, str(row.get("timestamp") or ""), saved))
    return turns


def _read_codex_turns(path: Path) -> list[Turn]:
    turns: list[Turn] = []
    for row in _read_jsonl_safe(path):
        rtype = row.get("type")
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        ts = str(row.get("timestamp") or "")
        if rtype == "response_item":
            role = payload.get("role")
            if role in {"user", "assistant"}:
                text, saved = _extract_text_blocks(payload.get("content"))
                if text or saved:
                    turns.append(Turn(len(turns), role, text, ts, saved))
            elif payload.get("type") in {"function_call", "custom_tool_call"}:
                tname = str(payload.get("name") or "")
                if "memory_save" in tname:
                    turns.append(Turn(len(turns), "tool", "[memory_save called]", ts, True))
        elif rtype == "event_msg":
            ptype = payload.get("type")
            if ptype == "user_message":
                text, saved = _extract_text_blocks(payload.get("message"))
                if text:
                    turns.append(Turn(len(turns), "user", text, ts, saved))
            elif ptype == "agent_message":
                text, saved = _extract_text_blocks(payload.get("message"))
                if text:
                    turns.append(Turn(len(turns), "assistant", text, ts, saved))
    return turns


def _read_omp_turns(path: Path) -> list[Turn]:
    turns: list[Turn] = []
    for row in _read_jsonl_safe(path):
        if row.get("type") != "message":
            continue
        msg = row.get("message") if isinstance(row.get("message"), dict) else {}
        role = str(msg.get("role") or "")
        if role not in {"user", "assistant"}:
            continue
        text, saved = _extract_text_blocks(msg.get("content"))
        if text or saved:
            turns.append(Turn(len(turns), role, text, str(row.get("timestamp") or ""), saved))
    return turns


def _read_kiro_turns(path: Path) -> list[Turn]:
    turns: list[Turn] = []
    for row in _read_jsonl_safe(path):
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        ptype = str(payload.get("type") or "").lower()
        ts = str(row.get("timestamp") or "")
        if ptype in {"user", "human"}:
            text, saved = _extract_text_blocks(payload.get("content"))
            if text or saved:
                turns.append(Turn(len(turns), "user", text, ts, saved))
        elif ptype in {"assistant", "ai", "model"}:
            text, saved = _extract_text_blocks(payload.get("content"))
            if text or saved:
                turns.append(Turn(len(turns), "assistant", text, ts, saved))
    return turns


def _read_agy_turns(path: Path) -> list[Turn]:
    turns: list[Turn] = []
    for row in _read_jsonl_safe(path):
        rtype = row.get("type")
        ts = str(row.get("created_at") or "")
        if rtype == "USER_INPUT":
            text, saved = _extract_text_blocks(row.get("content"))
            if text:
                turns.append(Turn(len(turns), "user", text, ts, saved))
        elif rtype == "PLANNER_RESPONSE":
            text, saved = _extract_text_blocks(row.get("content"))
            tcalls = row.get("tool_calls")
            if isinstance(tcalls, list):
                for tc in tcalls:
                    if isinstance(tc, dict) and "memory_save" in json.dumps(tc, ensure_ascii=False):
                        saved = True
            if text or saved:
                turns.append(Turn(len(turns), "assistant", text, ts, saved))
    return turns


def _read_opencode_turns(ref_path: str) -> list[Turn]:
    if "::" not in ref_path:
        return []
    db_str, sid = ref_path.rsplit("::", 1)
    db_path = Path(db_str)
    if not db_path.is_file():
        return []
    turns: list[Turn] = []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        try:
            msg_rows = conn.execute(
                "SELECT id, data, time_created FROM message WHERE session_id = ? ORDER BY time_created ASC",
                (sid,),
            ).fetchall()
            part_rows = conn.execute(
                "SELECT message_id, data FROM part WHERE session_id = ? ORDER BY time_created ASC",
                (sid,),
            ).fetchall()
            parts_by_msg: dict[str, list[dict[str, Any]]] = {}
            for mid, pdata in part_rows:
                try:
                    pobj = json.loads(pdata)
                except ValueError:
                    continue
                if isinstance(pobj, dict):
                    parts_by_msg.setdefault(str(mid), []).append(pobj)

            for mid, mdata, created in msg_rows:
                try:
                    mobj = json.loads(mdata)
                except ValueError:
                    continue
                if not isinstance(mobj, dict):
                    continue
                role = str(mobj.get("role") or "")
                if role not in {"user", "assistant"}:
                    continue
                mparts = parts_by_msg.get(str(mid), [])
                texts: list[str] = []
                saved = False
                for p in mparts:
                    ptype = str(p.get("type") or "")
                    if ptype == "text" and isinstance(p.get("text"), str):
                        texts.append(p["text"])
                    elif ptype in {"tool", "tool-invocation"} and "memory_save" in json.dumps(p):
                        saved = True
                joined = security.strip_injected_memory_blocks("\n".join(texts)).strip()
                if joined or saved:
                    turns.append(Turn(len(turns), role, joined, str(created or ""), saved))
        finally:
            conn.close()
    except sqlite3.Error:
        return []
    return turns


def read_session_turns(ref: SessionRef, *, after_index: int = 0) -> list[Turn]:
    """Read normalized turns for a session, optionally slicing after a watermark index."""
    if ref.harness == "claude":
        turns = _read_claude_turns(Path(ref.path))
    elif ref.harness == "codex":
        turns = _read_codex_turns(Path(ref.path))
    elif ref.harness == "omp":
        turns = _read_omp_turns(Path(ref.path))
    elif ref.harness == "kiro":
        turns = _read_kiro_turns(Path(ref.path))
    elif ref.harness == "agy":
        turns = _read_agy_turns(Path(ref.path))
    elif ref.harness == "opencode":
        turns = _read_opencode_turns(ref.path)
    else:
        return []
    return [t for t in turns if t.index >= after_index]


def find_session_by_id(
    root: Path,
    session_id: str,
    *,
    home: Path | None = None,
) -> SessionRef | None:
    """Locate a specific session by ID (or `harness/id` format) for targeted Dream verification."""
    cleaned = session_id.strip()
    if cleaned.startswith("session:"):
        cleaned = cleaned[len("session:") :].strip()
    cleaned = cleaned.split("#", 1)[0].strip()
    preferred_harness: str | None = None
    if "/" in cleaned:
        h, rest = cleaned.split("/", 1)
        if h in ALL_TRANSCRIPT_HARNESSES:
            preferred_harness = h
            cleaned = rest.strip()
    if not cleaned:
        return None

    harnesses = [preferred_harness] if preferred_harness else list(ALL_TRANSCRIPT_HARNESSES)
    # Search up to 365 days back for targeted provenance verification.
    for ref in list_recent_sessions(
        root, harnesses=harnesses, since_hours=24.0 * 365.0, limit=500, home=home
    ):
        if ref.session_id == cleaned or cleaned in ref.session_id or ref.session_id in cleaned:
            return ref
    return None


def format_turns_excerpt(
    turns: list[Turn],
    *,
    max_chars: int = 12_000,
    redact: bool = True,
) -> str:
    """Format newest turns up to max_chars with strict role labels and optional redaction."""
    rendered: list[str] = []
    used = 0
    for turn in reversed(turns):
        if turn.role == "tool":
            continue
        body = turn.text.strip()
        if not body:
            continue
        if len(body) > 2500:
            body = body[:2500] + "\n… [truncated]"
        chunk = f"[{turn.index}:{turn.role.upper()}]\n{body}\n"
        if redact:
            chunk = security.redact_for_llm(chunk)
        if used + len(chunk) > max_chars and rendered:
            break
        rendered.append(chunk)
        used += len(chunk)
    rendered.reverse()
    return "\n".join(rendered)
