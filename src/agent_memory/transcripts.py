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

import heapq
import json
import os
import re
import sqlite3
import stat
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import date, timedelta
from html import unescape
from pathlib import Path
from typing import Any

from . import core, security

ALL_TRANSCRIPT_HARNESSES = ("claude", "codex", "opencode", "omp", "kiro", "agy")
SELF_SESSION_MARKERS = (
    "You are an offline memory consolidation",
    "You extract durable cross-session memories",
    "Return ONLY a single valid JSON object",
)


@dataclass
class SessionRef:
    harness: str
    session_id: str
    path: str
    mtime: float
    project_match: bool = True
    root: Path | None = None
    base_dir: Path | None = None


@dataclass
class Turn:
    index: int
    role: str  # "user" | "assistant" | "tool"
    text: str
    timestamp: str = ""
    called_memory_save: bool = False


def _same_project(candidate_cwd: str | None, root: Path) -> bool:
    if not isinstance(candidate_cwd, str) or not os.path.isabs(os.path.expanduser(candidate_cwd)):
        return False
    cand = os.path.normpath(os.path.abspath(os.path.expanduser(candidate_cwd)))
    target = os.path.normpath(os.path.abspath(str(root)))
    if cand == target:
        return True
    if os.path.isdir(cand):
        try:
            return core.project_root(cand) == root
        except (OSError, SystemExit):
            return False
    return False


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


_BOILERPLATE_TAG = re.compile(
    r"<(/?)(HOOK_INSTRUCTION|system-reminder|environment_context|user_instructions|"
    r"ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|command-name|local-command-stdout|"
    r"command-message|command-args)\b[^<>]*>", re.I,
)


def clean_user_text(text: str) -> str:
    text = security.strip_paired_blocks(security.strip_injected_memory_blocks(text), _BOILERPLATE_TAG)
    text = text.replace("[injected-memory-omitted]", " ").strip()
    if text.startswith(("# AGENTS.md instructions for ", "# AGENTS.md instructions\n")):
        _, end, rest = text.partition("</INSTRUCTIONS>")
        text = rest if end else ""
    return re.sub(r"</?USER_REQUEST\b[^<>]*>", "", text, flags=re.I).strip()


@dataclass
class ReadBudget:
    deadline: float | None = None
    remaining: int = 32 * 1024 * 1024
    scan_failed: bool = False
    truncated_files: int = 0
    skipped_files: int = 0
    cap_hit: bool = False

    @property
    def file_truncated(self) -> bool:
        return self.truncated_files > 0

    @property
    def partial(self) -> bool:
        return self.scan_failed or self.file_truncated or self.cap_hit

    def expired(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline

    def skip(self, count: int = 1) -> None:
        self.scan_failed = True
        self.skipped_files += count


def _harness_bases(home: Path) -> dict[str, Path]:
    return {
        "claude": core.claude_config_dir() if os.getenv("CLAUDE_CONFIG_DIR") else home / ".claude",
        "codex": home / ".codex", "omp": home / ".omp", "kiro": home / ".kiro",
        "agy": home / ".gemini", "opencode": home / ".local",
    }


def _anchored(path: Path, base: Path) -> bool:
    if not path.is_relative_to(base) or core.resolve_inside(base, str(path)) != path:
        return False
    # The configured base may be a link. Reject links below it even if they resolve inside.
    return not any((base / part).is_symlink() for part in list(path.relative_to(base).parents)[:-1])


def _regular(path: Path, budget: ReadBudget | None = None) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        if budget:
            budget.skip()
        return False


def _read_jsonl_safe(path: Path, max_lines: int = 20_000, max_bytes: int = 8 * 1024 * 1024,
                     *, budget: ReadBudget | None = None, header: bool = False,
                     stop_at: str | None = None) -> list[dict[str, Any]]:
    rows = []
    if not _regular(path, budget):
        return rows
    try:
        with open(path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as fh:
            left = min(max_bytes, budget.remaining) if budget else max_bytes
            for _ in range(max_lines):
                if left <= 0 or (budget and budget.expired()):
                    break
                line = fh.readline(left)
                if not line:
                    break
                left -= len(line)
                if budget:
                    budget.remaining -= len(line)
                try:
                    obj = json.loads(line.decode("utf-8", "replace"))
                except (ValueError, RecursionError):
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
                    if stop_at and obj.get("type") == stop_at:
                        return rows
            if budget and budget.expired():
                budget.skip()
                if header:
                    return []
            elif budget and (not header or left <= 0) and fh.tell() < os.fstat(fh.fileno()).st_size:
                budget.truncated_files += 1
                if header:
                    # Incomplete metadata cannot prove project membership.
                    return []
    except OSError:
        if budget:
            budget.skip()
    return rows


_AGY_HOOK_PROJ_RE = re.compile(r'<shared_agent_memory\s+project="([^"]+)"')
_AGY_WORKSPACE_LINE_RE = re.compile(r"(?m)^(Workspace|Command Working Directory):[ \t]*(.+?)\s*$")


def _agy_matches_project(rows: list[dict], root: Path) -> bool:
    authoritative = []
    hints = []
    for row in rows:
        authoritative.extend(row[k] for k in ("cwd", "workspace", "workspace_root", "project") if row.get(k))
        for key in ("workspacePaths", "workspaces"):
            if isinstance(row.get(key), list):
                hints.extend(row[key])
        if row.get("type") == "SYSTEM_MESSAGE" or row.get("source") == "SYSTEM_SDK":
            content = str(row.get("content") or "")
            clean = security.strip_injected_memory_blocks(content)
            for label, path in _AGY_WORKSPACE_LINE_RE.findall(clean):
                (authoritative if label == "Workspace" else hints).append(path)
            for header, _, _ in security.injected_blocks(content):
                match = _AGY_HOOK_PROJ_RE.match(header)
                if match:
                    authoritative.append(unescape(match[1]))
    if authoritative:
        return all(_same_project(path, root) for path in authoritative)
    return any(_same_project(path, root) for path in hints)


def _codex_files(base: Path, since: float, budget: ReadBudget) -> Iterator[Path]:
    first = date.fromtimestamp(since) - timedelta(days=1)
    last = date.today() + timedelta(days=1)
    for folder, dirs, files in os.walk(base):
        if budget.expired():
            return
        here = Path(folder)
        parts = here.relative_to(base).parts
        depth = len(parts)
        if depth < 3 and all(p.isdigit() for p in parts):
            def allowed(name: str) -> bool:
                if not name.isdigit() or len(name) != (4 if depth == 0 else 2):
                    return True
                prefix = "-".join((*parts, name))
                return first.isoformat()[:len(prefix)] <= prefix <= last.isoformat()[:len(prefix)]
            dirs[:] = sorted(filter(allowed, dirs), reverse=True)
        for name in sorted(files, reverse=True):
            if name.endswith(".jsonl"):
                yield here / name


def _session_id(harness: str, path: Path, root: Path, budget: ReadBudget, *,
                base: Path | None = None, rows: list[dict] | None = None) -> str | None:
    base = base or _harness_bases(Path.home()).get(harness)
    if base is None or not _anchored(path, base) or not _regular(path, budget):
        return None
    if harness == "kiro":
        meta = path.with_name("session.json")
        if not _anchored(meta, base) or not _regular(meta):
            return None
        size = meta.stat().st_size
        if size > min(256 * 1024, budget.remaining):
            budget.truncated_files += 1
            return None
        budget.remaining -= size
        with open(meta, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as fh:
            row = json.loads(fh.read(size))
        if isinstance(row, dict):
            for key in ("workspacePaths", "rootPaths"):
                if isinstance(row.get(key), list) and any(_same_project(v, root) for v in row[key]):
                    return str(row.get("id") or path.parent.name)
        return None
    if rows is None:
        rows = _read_jsonl_safe(path, 1 if harness == "omp" else 20, 512 * 1024,
                                budget=budget, header=True, stop_at="session_meta" if harness == "codex" else None)
    if harness == "claude":
        cwds = [r["cwd"] for r in rows if "cwd" in r]
        if cwds and all(_same_project(cwd, root) for cwd in cwds):
            return path.stem
    elif harness == "agy":
        if _agy_matches_project(rows, root):
            return path.parents[2].name
    elif harness == "omp":
        if rows and rows[0].get("type") == "session" and _same_project(rows[0].get("cwd"), root):
            return str(rows[0].get("id") or path.stem)
    elif harness == "codex":
        for row in rows:
            if row.get("type") == "session_meta" and isinstance(row.get("payload"), dict):
                meta = row["payload"]
                roots = meta.get("runtime_workspace_roots")
                if _same_project(meta.get("cwd"), root) or (
                    meta.get("cwd") in (None, "") and isinstance(roots, list) and any(_same_project(v, root) for v in roots)
                ):
                    return str(meta.get("session_id") or meta.get("id") or path.stem)
                break
    return None


def _connect(path: Path, budget: ReadBudget) -> sqlite3.Connection:
    conn = sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0)
    if hasattr(conn, "setlimit"):
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, min(8 * 1024 * 1024, budget.remaining))
    conn.set_progress_handler(lambda: int(budget.expired()), 1000)
    return conn


def _opencode_project_columns(conn: sqlite3.Connection) -> list[str]:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(session)")}
    return [name for name in ("directory", "path") if name in columns]


def _opencode_matches(root: Path, *paths: str | None) -> bool:
    supplied = [p for p in paths if p not in (None, "")]
    return bool(supplied) and all(_same_project(p, root) for p in supplied)


def _list_opencode_sessions(root: Path, since: float, home: Path, budget: ReadBudget) -> list[SessionRef]:
    base = _harness_bases(home)["opencode"]
    db = base / "share/opencode/opencode.db"
    if not _anchored(db, base) or not _regular(db):
        return []
    out = []
    try:
        conn = _connect(db, budget)
        try:
            columns = _opencode_project_columns(conn)
            if not columns:
                return []
            predicate = f"matches_project({', '.join(columns)})"
            conn.create_function("matches_project", len(columns), lambda *paths: _opencode_matches(root, *paths))
            rows = conn.execute(
                "SELECT id, time_updated FROM session WHERE time_updated >= ? "
                f"AND ({predicate}) "
                "ORDER BY time_updated DESC LIMIT 201", (int(since * 1000),)
            )
            for sid, updated in rows:
                if len(out) >= 200:
                    budget.cap_hit = True
                    break
                if budget.expired():
                    budget.skip()
                    break
                mtime = updated / 1000.0 if isinstance(updated, (int, float)) else 0.0
                out.append(SessionRef("opencode", str(sid), f"{db}::{sid}", mtime,
                                      root=root, base_dir=base))
        finally:
            conn.close()
    except sqlite3.Error:
        budget.skip()
    return out


def _recent_files(paths: Iterable[Path], since: float, budget: ReadBudget,
                  limit: int) -> Iterator[tuple[float, Path]]:
    count = 0
    for path in paths:
        if budget.expired():
            budget.skip()
            break
        try:
            st = path.lstat()
        except OSError:
            budget.skip()
            continue
        if stat.S_ISREG(st.st_mode) and st.st_mtime >= since:
            count += 1
            if count > limit:
                budget.cap_hit = True
                budget.skipped_files += 1
            # Later files may be newer, even after the heap is full.
            yield st.st_mtime, path


def list_recent_sessions(
    root: Path, *, harnesses: list[str] | None = None, since_hours: float = 168.0,
    limit: int = 20, home: Path | None = None, deadline_s: float | None = None,
    stats: dict | None = None, budget: ReadBudget | None = None,
) -> list[SessionRef]:
    """Bound work per harness independently of the project result limit."""
    budget = budget or ReadBudget(
        time.monotonic() + deadline_s if deadline_s is not None else None,
        remaining=2**63 - 1,
    )
    home = (home or Path.home()).absolute()
    since = max(0.0, time.time() - since_hours * 3600)
    bases = _harness_bases(home)
    sources = {
        "claude": (bases["claude"] / "projects" / core.sanitize_path(str(root))).glob("*.jsonl"),
        "codex": _codex_files(bases["codex"] / "sessions", since, budget),
        "omp": (bases["omp"] / "agent/sessions").rglob("*.jsonl"),
        "kiro": (bases["kiro"] / "sessions").rglob("messages.jsonl"),
        "agy": (bases["agy"] / "antigravity-cli/brain").glob("*/.system_generated/logs/transcript.jsonl"),
    }
    sessions = []
    for harness in dict.fromkeys(harnesses or ALL_TRANSCRIPT_HARNESSES):
        if budget.expired() or budget.remaining <= 0:
            budget.skip()
            break
        if harness == "opencode":
            sessions.extend(_list_opencode_sessions(root, since, home, budget))
            continue
        candidate_limit = 200
        candidates = _recent_files(sources.get(harness, ()), since, budget, candidate_limit)
        newest = heapq.nlargest(candidate_limit, candidates)
        for i, (mt, path) in enumerate(newest):
            if budget.expired() or budget.remaining <= 0:
                budget.skip(len(newest) - i)
                break
            try:
                sid = _session_id(harness, path, root, budget, base=bases[harness])
            except (ValueError, OSError, RecursionError):
                budget.skip()
                continue
            if sid:
                sessions.append(SessionRef(harness, sid, str(path), mt, root=root, base_dir=bases[harness]))
    sessions = [s for s in sessions if re.fullmatch(r"[\w.:-]{1,255}", s.session_id)
                and not security.scan_text(s.session_id)]
    sessions.sort(key=lambda s: (-s.mtime, s.harness, s.session_id))
    if budget.expired() and not budget.scan_failed:
        budget.skip()
    if stats is not None:
        stats.update(partial=budget.partial, cap_hit=budget.cap_hit, skipped_files=budget.skipped_files,
                     truncated=len(sessions) > limit)
    return sessions[:limit]


# ----------------------------------------------------------- per-harness turn readers


def _read_claude_turns(path: Path, budget: ReadBudget | None = None, root: Path | None = None,
                       *, rows: list[dict] | None = None) -> list[Turn]:
    turns: list[Turn] = []
    if rows is None:
        rows = _read_jsonl_safe(path, budget=budget)
    for row in rows:
        if root is not None and "cwd" in row and not _same_project(row["cwd"], root):
            continue
        rtype = row.get("type")
        if rtype not in ("user", "assistant"):
            continue
        if row.get("isSidechain") or row.get("isMeta") is True:
            continue
        msg = row.get("message") if isinstance(row.get("message"), dict) else {}
        text, saved = _extract_text_blocks(msg.get("content") if msg else row.get("content"))
        if rtype == "user":
            text = clean_user_text(text)
        if text or saved:
            turns.append(Turn(len(turns), rtype, text, str(row.get("timestamp") or ""), saved))
    return turns


def _read_codex_turns(path: Path, budget: ReadBudget | None = None, *, rows: list[dict] | None = None) -> list[Turn]:
    if rows is None:
        rows = _read_jsonl_safe(path, budget=budget)
    turns: list[Turn] = []
    # Pair opposite-stream mirrors one-to-one. Never merge same-stream repeats.
    pending: list[tuple[str, str, str, int]] = []
    for row in rows:
        stream = row.get("type")
        payload = row.get("payload")
        if not isinstance(payload, dict):
            continue
        ts = str(row.get("timestamp") or "")
        if stream == "response_item":
            role = payload.get("role")
            if payload.get("type") in {"function_call", "custom_tool_call"}:
                if "memory_save" in str(payload.get("name")):
                    turns.append(Turn(len(turns), "tool", "[memory_save called]", ts, True))
                continue
            content = payload.get("content")
        elif stream == "event_msg":
            role = {"user_message": "user", "agent_message": "assistant"}.get(str(payload.get("type")))
            content = payload.get("message")
        else:
            continue
        if role not in ("user", "assistant"):
            continue
        text, saved = _extract_text_blocks(content)
        if role == "user":
            text = clean_user_text(text)
        if not text and not saved:
            continue
        if pending and pending[-1][1] != role:
            pending.clear()
        norm = " ".join(text.split())
        for i, (other, who, value, idx) in enumerate(pending):
            if stream != other and who == role and value == norm:
                pending.pop(i)
                turns[idx].called_memory_save |= saved
                break
        else:
            pending.append((stream, role, norm, len(turns)))
            pending = pending[-8:]
            turns.append(Turn(len(turns), role, text, ts, saved))
    return turns


def _read_omp_turns(path: Path, budget: ReadBudget | None = None, *, rows: list[dict] | None = None) -> list[Turn]:
    if rows is None:
        rows = _read_jsonl_safe(path, budget=budget)
    turns: list[Turn] = []
    for row in rows:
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


def _read_kiro_turns(path: Path, budget: ReadBudget | None = None, *, rows: list[dict] | None = None) -> list[Turn]:
    if rows is None:
        rows = _read_jsonl_safe(path, budget=budget)
    turns: list[Turn] = []
    for row in rows:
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


def _read_agy_turns(path: Path, budget: ReadBudget | None = None, *, rows: list[dict] | None = None) -> list[Turn]:
    if rows is None:
        rows = _read_jsonl_safe(path, budget=budget)
    turns: list[Turn] = []
    for row in rows:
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


def _read_opencode_turns(ref_path: str, root: Path | None, budget: ReadBudget) -> list[Turn]:
    if "::" not in ref_path or root is None:
        return []
    db_str, sid = ref_path.rsplit("::", 1)
    db_path = Path(db_str)
    if not _regular(db_path, budget) or budget.expired():
        budget.scan_failed = True
        return []
    turns: list[Turn] = []
    try:
        conn = _connect(db_path, budget)
        try:
            conn.execute("BEGIN")
            columns = ", ".join(_opencode_project_columns(conn))
            if not columns:
                return []
            row = conn.execute(f"SELECT {columns} FROM session WHERE id = ?", (sid,)).fetchone()
            if not row or not _opencode_matches(root, *row):
                return []

            left = 8 * 1024 * 1024
            truncated = False

            def read_rows(columns: str, table: str) -> list[tuple]:
                nonlocal left, truncated
                rows = []
                sql = (f"SELECT {columns} FROM {table} WHERE session_id = ? "
                       "ORDER BY time_created ASC LIMIT 5001")
                for record in conn.execute(sql, (sid,)):
                    if budget.expired():
                        budget.skip()
                        break
                    size = len(record[1].encode()) if isinstance(record[1], str) else len(record[1] or b"")
                    if len(rows) == 5000 or size > min(left, budget.remaining):
                        truncated = True
                        break
                    left -= size
                    budget.remaining -= size
                    rows.append(record)
                return rows

            msg_rows = read_rows("id, data, time_created", "message")
            part_rows = read_rows("message_id, data", "part")
            if truncated:
                budget.truncated_files += 1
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
    except sqlite3.DataError:
        # SQLite enforces SQLITE_LIMIT_LENGTH before returning an oversized row.
        budget.truncated_files += 1
        return []
    except (sqlite3.Error, OSError, TypeError, RecursionError):
        budget.skip()
        return []
    return turns


def read_session_turns(ref: SessionRef, *, after_index: int = 0,
                       budget: ReadBudget | None = None) -> list[Turn]:
    readers = {"codex": _read_codex_turns, "omp": _read_omp_turns,
               "kiro": _read_kiro_turns, "agy": _read_agy_turns}
    budget = budget or ReadBudget()
    base = ref.base_dir or _harness_bases(Path.home()).get(ref.harness)
    if ref.root is None or base is None:
        return []
    if ref.harness == "opencode":
        db, _, sid = ref.path.rpartition("::")
        if sid != ref.session_id or not _anchored(Path(db), base):
            return []
        turns = _read_opencode_turns(ref.path, ref.root, budget)
    elif ref.harness in readers or ref.harness == "claude":
        path = Path(ref.path)
        if not _anchored(path, base):
            return []
        rows = _read_jsonl_safe(path, budget=budget)
        try:
            metadata = rows if ref.harness == "agy" else rows[:20]
            sid = _session_id(ref.harness, path, ref.root, budget, base=base, rows=metadata)
        except (ValueError, OSError, RecursionError):
            budget.skip()
            return []
        if sid != ref.session_id:
            return []
        if ref.harness == "claude":
            turns = _read_claude_turns(path, budget, ref.root, rows=rows)
        else:
            turns = readers[ref.harness](path, budget, rows=rows)
    else:
        return []
    cleaned = []
    for turn in turns:
        if turn.role == "user" and ref.harness not in ("claude", "codex"):
            turn.text = clean_user_text(turn.text)
        if turn.text or turn.called_memory_save:
            turn.index = len(cleaned)
            cleaned.append(turn)
    return cleaned[max(0, after_index):]


def parse_session_source(source: str) -> tuple[str | None, str, int | None]:
    value = source.strip().removeprefix("session:").strip()
    match = re.fullmatch(r"(?:(\w+)/)?([\w.:-]+)(?:#turn=(\d+))?", value)
    if not match or (match[1] and match[1] not in ALL_TRANSCRIPT_HARNESSES):
        raise ValueError("invalid session reference, expected harness/id")
    return match[1], match[2], int(match[3]) if match[3] else None


def find_session_by_id(root: Path, session_id: str, *, home: Path | None = None,
                       stats: dict | None = None) -> SessionRef | None:
    harness, sid, _ = parse_session_source(session_id)
    if stats is None:
        stats = {}
    refs = list_recent_sessions(root, harnesses=[harness] if harness else None,
                                since_hours=365 * 24, limit=1200, home=home, stats=stats,
                                budget=ReadBudget(deadline=time.monotonic() + 2.0, remaining=32 * 1024 * 1024))
    matches = [r for r in refs if r.session_id == sid]
    if not matches and stats["partial"]:
        raise ValueError("incomplete scan, retry with narrower scope or exact harness")
    if not matches and harness and len(sid) >= 8:
        matches = [r for r in refs if r.session_id.startswith(sid)]
    if len(matches) > 1:
        raise ValueError("ambiguous session: " + ", ".join(f"{r.harness}/{r.session_id}" for r in matches))
    return matches[0] if matches else None


_FENCE = re.compile(r"^(\x60{3,}|~{3,})[^\n]*\n(.*?)^\1[ \t]*$", re.M | re.S)


def _collapse(match: re.Match) -> str:
    lines = len(match[2].splitlines())
    return f"[code block: {lines} lines omitted]" if lines > 10 else match[0]


def _shorten(body: str, head: int, tail: int) -> str:
    cut = len(body) - head - tail
    if cut <= 0:
        return body
    return body[:head] + f"\n[… {cut} chars truncated …]\n" + (body[-tail:] if tail else "")


def format_turns_excerpt_with_meta(
    turns: list[Turn], *, max_chars: int = 12_000, redact: bool = True,
    user_only: bool = False, focus_turn: int | None = None,
) -> tuple[str, list[Turn], dict[str, int]]:
    """Select by role and priority, then render in order. Metadata contains only visible text."""
    pools: dict[str, list[Turn]] = {"user": [], "assistant": []}
    sizes = dict.fromkeys(pools, 0)
    headers = {}
    for t in turns:
        if t.role not in pools or (user_only and t.role != "user"):
            continue
        body = (security.redact_for_llm(t.text) if redact else security.sanitize_transcript_for_display(t.text)).strip()
        if not body:
            continue
        if t.role == "assistant":
            body = _FENCE.sub(_collapse, body)
            head, tail = 200, 400
        else:
            head, tail = 900, 300
        if len(body) > head + tail:
            body = _shorten(body, head, tail)
        headers[t.index] = f"[{t.index}:{t.role.upper()}]\n"
        pools[t.role].append(replace(t, text=body))
        sizes[t.role] += len(headers[t.index]) + len(body) + 2

    def notice(u: int, a: int) -> str:
        return f"[omitted: {u} earlier user turns, {a} assistant turns]\n" if u or a else ""

    total = sum(sizes.values())
    available = max_chars + 1
    if total > available and sum(map(len, pools.values())) > 1:
        available -= len(notice(len(pools["user"]), len(pools["assistant"])))
    available = max(0, available)
    user = min(sizes["user"], max(available * 3 // 5, available - sizes["assistant"]))
    selected = []
    omitted = {}
    pool_clipped = set()
    for role, pool in pools.items():
        left = user if role == "user" else available - user
        if focus_turn is None:
            pool.reverse()
        else:
            pool.sort(key=lambda t: (abs(t.index - focus_turn), -t.index))
        count = 0
        for turn in pool:
            room = left - len(headers[turn.index]) - 2
            if room < len(turn.text):
                if room < 45:
                    break
                pool_clipped.add(turn.index)
                keep = room - 36
                head = keep * 3 // 4 if role == "user" else keep // 3
                turn = replace(turn, text=_shorten(turn.text, head, keep - head))
            selected.append(turn)
            count += 1
            left = room - len(turn.text)
        omitted[role] = len(pool) - count
    selected.sort(key=lambda t: t.index)
    omitted_indices = headers.keys() - {t.index for t in selected}
    if focus_turn is not None and pool_clipped:
        boundary = min(omitted_indices, default=turns[-1].index + 1)
        prefix_turns = [t for t in selected if t.index < boundary]
        # Keep the first turn for progress, then stop at the earliest clipped role.
        deferred = next((t for t in prefix_turns[1:] if t.index in pool_clipped), None)
        if deferred is not None:
            selected.remove(deferred)
            omitted[deferred.role] += 1
            omitted_indices.add(deferred.index)
    prefix = notice(omitted["user"], omitted["assistant"])
    excerpt = prefix + "\n\n".join(headers[t.index] + t.text for t in selected)
    contiguous = min(omitted_indices) - 1 if omitted_indices else (turns[-1].index if turns else -1)
    return excerpt[:max(0, max_chars)], selected, {
        "omitted_user": omitted["user"], "omitted_assistant": omitted["assistant"],
        "highest_contiguous_index": contiguous,
    }


def format_turns_excerpt(
    turns: list[Turn], *, max_chars: int = 12_000, redact: bool = True,
    user_only: bool = False, focus_turn: int | None = None,
) -> str:
    return format_turns_excerpt_with_meta(turns, max_chars=max_chars, redact=redact,
                                          user_only=user_only, focus_turn=focus_turn)[0]
