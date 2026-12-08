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
