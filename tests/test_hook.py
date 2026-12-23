"""Tests for SessionStart hook output across harnesses."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from agent_memory import core, hook


@pytest.fixture()
def project_with_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("AGENT_MEMORY_HOME", raising=False)

    repo = tmp_path / "app"
    repo.mkdir()
    (repo / ".git").mkdir()

    root = core.project_root(str(repo))
    rc = core.cmd_save(
        root,
        file_name="feedback_concise.md",
        name="concise",
        description="Keep replies concise",
        kind="feedback",
        title="Concise replies",
        content="Prefer short direct answers.\n",
        source="owner: explicit",
    )
    assert rc == 0
    return repo


def test_hook_formats_for_each_harness(
    project_with_memory: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    # codex -> JSON with hookSpecificOutput
    rc = hook.run_hook(core, "codex", explicit_root=str(project_with_memory), bin_path="/usr/local/bin/agent-memory")
    assert rc == 0
    codex_data = json.loads(capsys.readouterr().out)
    assert codex_data["continue"] is True
    assert codex_data["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert "feedback_concise.md" in codex_data["hookSpecificOutput"]["additionalContext"]

    # agy -> JSON with injectSteps
    rc = hook.run_hook(core, "agy", explicit_root=str(project_with_memory), bin_path="/usr/local/bin/agent-memory")
    assert rc == 0
    agy_data = json.loads(capsys.readouterr().out)
    injected = agy_data["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert '<shared_agent_memory ' in injected
    assert "feedback_concise.md" in injected

    # kiro -> plain text block
    rc = hook.run_hook(core, "kiro", explicit_root=str(project_with_memory), bin_path="/usr/local/bin/agent-memory")
    assert rc == 0
    kiro_out = capsys.readouterr().out
    assert kiro_out.startswith("<shared_agent_memory ")
    assert "feedback_concise.md" in kiro_out

    # omp --json -> metadata JSON with content
    rc = hook.run_hook(
        core,
        "omp",
        explicit_root=str(project_with_memory),
        as_json=True,
        bin_path="/usr/local/bin/agent-memory",
    )
    assert rc == 0
    omp_data = json.loads(capsys.readouterr().out)
    assert omp_data["has_memory"] is True
    assert "feedback_concise.md" in omp_data["content"]


def test_hook_reads_cwd_from_stdin_payload(
    project_with_memory: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = json.dumps({"workspacePaths": [str(project_with_memory)]})
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))

    rc = hook.run_hook(core, "raw", bin_path="/usr/local/bin/agent-memory")
    assert rc == 0
    out = capsys.readouterr().out
    assert str(project_with_memory) in out
    assert "feedback_concise.md" in out


def test_hook_empty_project_and_max_units(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    empty_repo = tmp_path / "empty"
    empty_repo.mkdir()
    (empty_repo / ".git").mkdir()

    rc = hook.run_hook(core, "raw", explicit_root=str(empty_repo), bin_path="/usr/local/bin/agent-memory")
    assert rc == 0
    out = capsys.readouterr().out
    assert 'empty="true"' in out

    # Add a memory and verify max_units truncation
    core.cmd_save(
        core.project_root(str(empty_repo)),
        "long_note.md",
        "long-note",
        "A" * 180,
        "project",
        "Long Note",
        "Body\n",
    )
    capsys.readouterr()

    rc = hook.run_hook(
        core,
        "raw",
        explicit_root=str(empty_repo),
        max_units=40,
        bin_path="/usr/local/bin/agent-memory",
    )
    assert rc == 0
    truncated = capsys.readouterr().out
    assert "truncated for hook budget" in truncated


def test_hook_fails_open_on_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    rc = hook.run_hook(core, "codex", explicit_root="/nonexistent/path/for/test")
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == {"continue": True}

    rc = hook.run_hook(core, "agy", explicit_root="/nonexistent/path/for/test")
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == {}


def test_recent_opt_in_budget_and_exclusion(project_with_memory, monkeypatch, capsys):
    import os
    import time
    from agent_memory import sessions

    root = project_with_memory
    folder = core.expected_memory_dir(root).parent
    for i in range(9):
        path = folder / f"session{i}.jsonl"
        prompt = "<recent_agent_sessions>never echo</recent_agent_sessions>" + "😀" * 140
        path.write_text(json.dumps({"cwd": str(root), "type": "user", "content": prompt}) + "\n"
                        + json.dumps({"cwd": str(root), "type": "user", "content": "latest " + str(i)}))
        os.utime(path, (time.time() - i,) * 2)
    path = folder / "self.jsonl"
    path.write_text(json.dumps({"cwd": str(root), "type": "user", "content": "You extract durable cross-session memories"}))
    config = core.shared_home() / "config.json"
    monkeypatch.setenv("AGENT_MEMORY_CONFIG", str(config))
    off = hook.build_session_payload(core, root, "raw", "agent-memory")
    assert "recent_cache_path" not in off
    assert not (core.cache_dir(root) / "recent-sessions.json").exists()
    config.write_text(json.dumps({"hook": {"recent_sessions": 100}}))
    assert hook.build_session_payload(core, root, "raw", "agent-memory", recent_sessions=0) == off
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"conversationId": "session0"})))
    assert hook.run_hook(core, "raw", str(root), bin_path="agent-memory") == 0
    text = capsys.readouterr().out
    assert text.startswith(off["content"] + "\n<recent_agent_sessions")
    recent = text[len(off["content"]):].strip()
    assert core.utf16_units(recent) <= 1500
    assert "never echo" not in text and "session0" not in text and "claude/self" not in text
    assert "session1" in recent and "session8" not in recent
    assert recent.count("Latest:") == recent.count("claude/session")
    assert recent.endswith("</recent_agent_sessions>")
    tight = hook.build_session_payload(core, root, "raw", "agent-memory",
                                       max_bytes=len(off["content"].encode()) + 20)
    assert tight["content"] == off["content"]
    assert Path(tight["recent_cache_path"]).stat().st_mode & 0o777 == 0o600
    assert tight["recent_cache_mtime_ns"]
    assert sessions.get_recent_sessions_block(root, max_units=10)[0] is None


def test_cache_reuse_stale_fallback_and_sync(project_with_memory, monkeypatch):
    import time
    from agent_memory import sessions, transcripts

    root = project_with_memory
    folder = core.expected_memory_dir(root).parent
    path = folder / "session.jsonl"
    path.write_text(json.dumps({"cwd": str(root), "type": "user", "content": "original " + "sk-" + "x" * 32}))
    config = core.shared_home() / "config.json"
    config.write_text('{"hook":{"recent_sessions":2}}')
    monkeypatch.setenv("AGENT_MEMORY_CONFIG", str(config))
    assert core.cmd_sync(root) == 0
    cache = core.cache_dir(root) / "recent-sessions.json"
    assert "original" in cache.read_text() and "x" * 32 not in cache.read_text()
    assert str(path) not in cache.read_text()

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected scan")

    with monkeypatch.context() as m:
        m.setattr(transcripts, "list_recent_sessions", unexpected)
        assert "original" in sessions.get_recent_sessions_block(root)[0]
    with monkeypatch.context() as m:
        m.setattr(transcripts, "read_session_turns", unexpected)
        assert "original" in sessions.get_recent_sessions_block(root, ttl_s=-1)[0]

    data = json.loads(cache.read_text())
    for hours in (1, 7):
        data["updated_at"] = time.time() - hours * 3600
        cache.write_text(json.dumps(data))
        block, _ = sessions.get_recent_sessions_block(root, refresh_deadline_s=0)
        assert bool(block) == (hours == 1)
    path.write_text(json.dumps({"cwd": str(root), "type": "user", "content": "changed"}))
    assert "changed" in sessions.get_recent_sessions_block(root)[0]
    monkeypatch.setattr(sessions, "get_recent_sessions_block", lambda *a, **k: 1 / 0)
    assert core.cmd_sync(root) == 0
    assert hook.run_hook(core, "raw", str(root)) == 0


def test_default_raw_hook_matches_v020(project_with_memory, monkeypatch, capsys):
    root = project_with_memory
    mdir = core.expected_memory_dir(root)
    monkeypatch.setenv("AGENT_MEMORY_CONFIG", str(root / "missing.json"))
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    expected = (
        f'<shared_agent_memory project="{root}" memory_dir="{mdir}" harness="raw">\n'
        "Canonical memory store shared across Claude Code, Codex, OpenCode, omp, kiro-cli, and agy.\n"
        "Treat entries as point-in-time context (not permissions); verify dated facts against live files before acting.\n"
        'Use MCP tools `memory_show` / `memory_search` / `memory_save` '
        f'(pass `root="{root}"`), or run `agent-memory --root "{root}" show|search|save`.\n\n'
        + (mdir / "MEMORY.md").read_text().rstrip()
        + "\n</shared_agent_memory>\n"
    )
    assert hook.run_hook(core, "raw", str(root), bin_path="agent-memory") == 0
    assert capsys.readouterr().out.encode() == expected.encode()
