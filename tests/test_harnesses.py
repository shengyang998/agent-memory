"""Tests for cross-harness installation, status inspection, and uninstallation."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from agent_memory import cli, core, harnesses


def _make_env(tmp_path: Path) -> tuple[harnesses.HarnessEnv, Path]:
    home = tmp_path / "home"
    home.mkdir()
    bin_path = home / ".local" / "bin" / "agent-memory"
    env = harnesses.HarnessEnv(
        home=home,
        bin_path=bin_path,
        date_tag="20260101",
        check_binaries=False,
    )
    repo = tmp_path / "project"
    repo.mkdir()
    (repo / ".git").mkdir()
    return env, repo


def test_normalize_harnesses_aliases() -> None:
    assert harnesses.normalize_harnesses(None) == list(harnesses.ALL_HARNESSES)
    assert harnesses.normalize_harnesses(["cc,oh-my-pi", "antigravity"]) == ["claude", "omp", "agy"]
    assert harnesses.normalize_harnesses(["kiro-cli"]) == ["kiro"]
    with pytest.raises(ValueError):
        harnesses.normalize_harnesses(["unknown-tool"])


def test_install_dry_run_makes_no_changes(tmp_path: Path) -> None:
    env, _repo = _make_env(tmp_path)
    rc, msgs, errs = harnesses.install_harnesses(list(harnesses.ALL_HARNESSES), env=env, dry_run=True)
    assert rc == 0
    assert errs == []
    assert any("would create" in m for m in msgs)
    assert list(env.home.iterdir()) == []


def test_install_status_idempotency_and_uninstall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, repo = _make_env(tmp_path)
    monkeypatch.setenv("HOME", str(env.home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("AGENT_MEMORY_HOME", raising=False)

    # Pre-populate existing user configs to verify preservation.
    codex_dir = env.home / ".codex"
    codex_dir.mkdir(parents=True)
    (codex_dir / "AGENTS.md").write_text("# Personal rules\n\nKeep answers simple.\n", encoding="utf-8")

    oc_dir = env.home / ".config" / "opencode"
    oc_dir.mkdir(parents=True)
    (oc_dir / "opencode.json").write_text(json.dumps({"plugins": ["other-plugin"]}), encoding="utf-8")

    agy_dir = env.home / ".gemini" / "config"
    agy_dir.mkdir(parents=True)
    (agy_dir / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"existing-server": {"command": "/bin/true", "args": []}}}),
        encoding="utf-8",
    )

    # First install
    rc, msgs, errs = harnesses.install_harnesses(list(harnesses.ALL_HARNESSES), env=env)
    assert rc == 0
    assert errs == []
    assert msgs

    # User preamble and sibling entries preserved
    codex_md = (codex_dir / "AGENTS.md").read_text(encoding="utf-8")
    assert "Keep answers simple." in codex_md
    assert harnesses.MD_BEGIN in codex_md

    agy_mcp = json.loads((agy_dir / "mcp_config.json").read_text(encoding="utf-8"))
    assert "existing-server" in agy_mcp["mcpServers"]
    assert "agent-memory" in agy_mcp["mcpServers"]

    oc_cfg = json.loads((oc_dir / "opencode.json").read_text(encoding="utf-8"))
    assert oc_cfg["plugins"] == ["other-plugin", "opencode-claude-memory"]

    # Second install is idempotent
    rc2, msgs2, errs2 = harnesses.install_harnesses(list(harnesses.ALL_HARNESSES), env=env)
    assert rc2 == 0
    assert errs2 == []
    assert all(m.startswith(("unchanged:", "verified:")) for m in msgs2)

    # Status reports all 6 harnesses SHARED
    report = harnesses.inspect_harnesses(core, core.project_root(str(repo)), env=env)
    assert report["ok"] is True
    table = harnesses.format_status_table(report)
    assert table.count("SHARED") == 6

    # Uninstall cleans up managed wiring while keeping user entries
    rc3, _msgs3, errs3 = harnesses.uninstall_harnesses(list(harnesses.ALL_HARNESSES), env=env)
    assert rc3 == 0
    assert errs3 == []
    assert not (env.home / ".omp" / "agent" / "extensions" / "agent-memory.ts").exists()
    assert not (env.home / ".kiro" / "hooks" / "agent-memory.json").exists()
    assert not (env.home / ".kiro" / "steering" / "agent-memory.md").exists()

    agy_mcp_after = json.loads((agy_dir / "mcp_config.json").read_text(encoding="utf-8"))
    assert "existing-server" in agy_mcp_after["mcpServers"]
    assert "agent-memory" not in agy_mcp_after["mcpServers"]


def test_status_detects_parallel_store_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, repo = _make_env(tmp_path)
    monkeypatch.setenv("HOME", str(env.home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)

    (env.home / ".config" / "opencode").mkdir(parents=True)
    (env.home / ".config" / "opencode" / "opencode.json").write_text("{}", encoding="utf-8")
    harnesses.install_harnesses(list(harnesses.ALL_HARNESSES), env=env)

    # Inject conflicts for codex, omp, opencode, and kiro
    cfg = env.home / ".codex" / "config.toml"
    cfg.write_text("[features]\nmemories = true\n\n" + cfg.read_text(encoding="utf-8"), encoding="utf-8")

    omp_cfg = env.home / ".omp" / "agent" / "config.yml"
    omp_cfg.parent.mkdir(parents=True, exist_ok=True)
    omp_cfg.write_text("memory:\n  backend: local\n", encoding="utf-8")

    legacy = env.home / ".config" / "opencode" / "plugins" / "codex-memory.ts"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text("// legacy\n", encoding="utf-8")

    kiro_db = env.home / ".kiro" / "identities" / "default" / "memories.db"
    kiro_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(kiro_db)
    conn.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, content TEXT)")
    conn.execute("INSERT INTO memories (content) VALUES ('separate note')")
    conn.commit()
    conn.close()

    report = harnesses.inspect_harnesses(core, core.project_root(str(repo)), env=env)
    assert report["ok"] is False
    by_name = {item["harness"]: item for item in report["harnesses"]}
    assert by_name["codex"]["native_store_conflict"] is True
    assert by_name["omp"]["native_store_conflict"] is True
    assert by_name["opencode"]["native_store_conflict"] is True
    assert by_name["kiro"]["native_store_conflict"] is True


def test_resolve_bin_path_preserves_symlink_and_ignores_pytest(tmp_path: Path) -> None:
    target = tmp_path / "venv" / "bin" / "agent-memory"
    target.parent.mkdir(parents=True)
    target.write_text("#!/bin/sh\n", encoding="utf-8")
    target.chmod(0o755)

    link = tmp_path / "local" / "bin" / "agent-memory"
    link.parent.mkdir(parents=True)
    link.symlink_to(target)

    # Keep the stable symlink path rather than dereferencing into the venv.
    assert cli.resolve_bin_path(str(link)) == link
    # Unrelated argv[0] like pytest must never be recorded as the hook command.
    assert cli.resolve_bin_path("/usr/bin/pytest").name == "agent-memory"


def test_cli_end_to_end_subprocess(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    repo = tmp_path / "demo"
    repo.mkdir()
    (repo / ".git").mkdir()

    oc_dir = home / ".config" / "opencode"
    oc_dir.mkdir(parents=True)
    (oc_dir / "opencode.json").write_text("{}", encoding="utf-8")

    cli_bin = Path(sys.executable).parent / "agent-memory"
    assert cli_bin.is_file()

    env = dict(os.environ)
    env["HOME"] = str(home)
    env.pop("CLAUDE_CONFIG_DIR", None)
    env.pop("AGENT_MEMORY_HOME", None)

    # 1. Install all harnesses
    subprocess.run([str(cli_bin), "install"], env=env, check=True, capture_output=True)

    # 2. Save a memory via CLI
    subprocess.run(
        [
            str(cli_bin),
            "--root",
            str(repo),
            "save",
            "--file",
            "feedback_e2e.md",
            "--name",
            "e2e",
            "--description",
            "End to end CLI test",
            "--type",
            "feedback",
            "--source",
            "file: tests/test_harnesses.py",
            "--content",
            "Verified across CLI, hook, and status.",
        ],
        env=env,
        check=True,
        capture_output=True,
    )

    # 3. Verify status --json
    st = subprocess.run(
        [str(cli_bin), "--root", str(repo), "status", "--json"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(st.stdout)
    assert report["ok"] is True
    assert report["store_health"]["ok"] is True

    # 4. Run hook agy and confirm injected content + recorded bin_path
    hk = subprocess.run(
        [str(cli_bin), "--root", str(repo), "hook", "agy"],
        env=env,
        input="{}",
        check=True,
        capture_output=True,
        text=True,
    )
    hk_data = json.loads(hk.stdout)
    injected = hk_data["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "feedback_e2e.md" in injected
    assert str(cli_bin) in injected

    # 5. Uninstall cleanly
    subprocess.run([str(cli_bin), "uninstall"], env=env, check=True, capture_output=True)

