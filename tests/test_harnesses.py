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

    # Codex user preamble remains after uninstall removes the managed block
    codex_md_after = (codex_dir / "AGENTS.md").read_text(encoding="utf-8")
    assert "Keep answers simple." in codex_md_after
    assert harnesses.MD_BEGIN not in codex_md_after
    assert not (agy_dir / "AGENTS.md").exists()


def test_install_preserves_existing_user_agents_md_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, repo = _make_env(tmp_path)
    monkeypatch.setenv("HOME", str(env.home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("AGENT_MEMORY_HOME", raising=False)

    # Pre-populate every global instruction file with custom user settings.
    shared_md = env.home / ".agents" / "AGENTS.md"
    shared_md.parent.mkdir(parents=True)
    shared_md.write_text("# Personal Shared Rules\n\nAlways respond in concise English.\n", encoding="utf-8")

    claude_md = env.home / ".claude" / "CLAUDE.md"
    claude_md.parent.mkdir(parents=True)
    claude_md.write_text("# Claude Rules\n\nPrefer pytest over unittest.\n", encoding="utf-8")

    oc_dir = env.home / ".config" / "opencode"
    oc_dir.mkdir(parents=True)
    oc_md = oc_dir / "AGENTS.md"
    oc_md.write_text(
        "# Personal OpenCode Rules\n\n## Memory\n\nKeep test RAM below 2GB.\n",
        encoding="utf-8",
    )
    (oc_dir / "opencode.json").write_text("{}", encoding="utf-8")

    codex_md = env.home / ".codex" / "AGENTS.md"
    codex_md.parent.mkdir(parents=True)
    codex_md.write_text("# Personal Codex Rules\n\nTalk to me ELI5 by default.\n", encoding="utf-8")

    agy_md = env.home / ".gemini" / "config" / "AGENTS.md"
    agy_md.parent.mkdir(parents=True)
    agy_md.write_text("# Personal Agy Rules\n\nExplain trade-offs first.\n", encoding="utf-8")

    # Pre-install status must not falsely report shared AGENTS.md as wired.
    pre_report = harnesses.inspect_harnesses(core, core.project_root(str(repo)), env=env)
    pre_by_name = {item["harness"]: item for item in pre_report["harnesses"]}
    assert pre_by_name["claude"]["instructions"] is False
    assert pre_by_name["omp"]["instructions"] is False

    # Install all harnesses and verify every user setting is preserved.
    rc, _msgs, errs = harnesses.install_harnesses(list(harnesses.ALL_HARNESSES), env=env)
    assert rc == 0
    assert errs == []

    expected_user_snippets = {
        shared_md: ("# Personal Shared Rules", "Always respond in concise English."),
        oc_md: ("# Personal OpenCode Rules", "## Memory", "Keep test RAM below 2GB."),
        codex_md: ("# Personal Codex Rules", "Talk to me ELI5 by default."),
        agy_md: ("# Personal Agy Rules", "Explain trade-offs first."),
    }
    for path, snippets in expected_user_snippets.items():
        text = path.read_text(encoding="utf-8")
        for snippet in snippets:
            assert snippet in text
        assert harnesses.MD_BEGIN in text
        assert harnesses.MD_END in text
        assert harnesses.OWNED_MD_MARKER not in text

    claude_text = claude_md.read_text(encoding="utf-8")
    assert "Prefer pytest over unittest." in claude_text
    assert "@~/.agents/AGENTS.md" in claude_text

    # Add trailing user settings AFTER the managed block, then reinstall with an updated bin_path.
    for idx, path in enumerate(expected_user_snippets):
        path.write_text(
            path.read_text(encoding="utf-8") + f"\n## User Footer {idx}\nKeep footer {idx}.\n",
            encoding="utf-8",
        )

    env_updated = harnesses.HarnessEnv(
        home=env.home,
        bin_path=env.home / "custom-bin" / "agent-memory",
        date_tag=env.date_tag,
        check_binaries=False,
    )
    rc2, _msgs2, errs2 = harnesses.install_harnesses(list(harnesses.ALL_HARNESSES), env=env_updated)
    assert rc2 == 0
    assert errs2 == []

    for idx, (path, snippets) in enumerate(expected_user_snippets.items()):
        text = path.read_text(encoding="utf-8")
        for snippet in snippets:
            assert snippet in text
        assert f"Keep footer {idx}." in text
        assert str(env_updated.bin_path) in text
        assert text.count(harnesses.MD_BEGIN) == 1
        assert text.count(harnesses.MD_END) == 1

    # Reinstall again with same bin_path is idempotent.
    rc3, msgs3, errs3 = harnesses.install_harnesses(list(harnesses.ALL_HARNESSES), env=env_updated)
    assert rc3 == 0
    assert errs3 == []
    assert all(m.startswith(("unchanged:", "verified:")) for m in msgs3)

    # Full uninstall removes only managed blocks and keeps all user settings.
    rc4, _msgs4, errs4 = harnesses.uninstall_harnesses(list(harnesses.ALL_HARNESSES), env=env_updated)
    assert rc4 == 0
    assert errs4 == []
    for idx, (path, snippets) in enumerate(expected_user_snippets.items()):
        assert path.is_file()
        text = path.read_text(encoding="utf-8")
        for snippet in snippets:
            assert snippet in text
        assert f"Keep footer {idx}." in text
        assert harnesses.MD_BEGIN not in text
        assert harnesses.MD_END not in text


def test_install_migrates_legacy_agents_md_without_losing_user_settings(tmp_path: Path) -> None:
    env, _repo = _make_env(tmp_path)

    shared_md = env.home / ".agents" / "AGENTS.md"
    shared_md.parent.mkdir(parents=True)
    shared_md.write_text(
        "# Shared agent instructions\n\n"
        "Always explain why before editing.\n\n"
        "## Shared agent memory (all harnesses)\n\n"
        "Old agent-memory content.\n\n"
        "Helper commands:\n\n"
        "    /old/bin/agent-memory index-add FILE         # index an existing topic\n\n"
        "Trailing user note without heading.\n",
        encoding="utf-8",
    )

    oc_dir = env.home / ".config" / "opencode"
    oc_dir.mkdir(parents=True)
    oc_md = oc_dir / "AGENTS.md"
    oc_md.write_text(
        "# Global instructions\n\n"
        "Prefer minimal diffs.\n\n"
        "## Memory\n\n"
        "One durable memory store is canonical for every harness: `/old/bin/agent-memory path`.\n"
        "- Treat memories as point-in-time context. Full protocol: `~/.agents/AGENTS.md`.\n\n"
        "## My Custom Section\n\n"
        "Keep functions small.\n",
        encoding="utf-8",
    )

    agy_md = env.home / ".gemini" / "config" / "AGENTS.md"
    agy_md.parent.mkdir(parents=True)
    agy_md.write_text(
        "# My Top Agy Rule\n\n"
        f"{harnesses.OWNED_MD_MARKER}\n"
        "# Shared Agent Memory (All Harnesses)\n\n"
        "All agent harnesses on this machine share `/old/bin/agent-memory path`.\n"
        "- **Rules**: Treat memories as point-in-time context. Full protocol: `~/.agents/AGENTS.md`.\n\n"
        "My custom trailing agy rule.\n",
        encoding="utf-8",
    )

    rc, _msgs, errs = harnesses.install_harnesses(["opencode", "agy"], env=env)
    assert rc == 0
    assert errs == []

    shared_after = shared_md.read_text(encoding="utf-8")
    assert "Always explain why before editing." in shared_after
    assert "Trailing user note without heading." in shared_after
    assert "/old/bin/agent-memory" not in shared_after
    assert str(env.bin_path) in shared_after
    assert shared_after.count(harnesses.MD_BEGIN) == 1

    oc_after = oc_md.read_text(encoding="utf-8")
    assert "Prefer minimal diffs." in oc_after
    assert "## My Custom Section" in oc_after
    assert "Keep functions small." in oc_after
    assert "/old/bin/agent-memory" not in oc_after
    assert str(env.bin_path) in oc_after
    assert oc_after.count(harnesses.MD_BEGIN) == 1

    agy_after = agy_md.read_text(encoding="utf-8")
    assert "# My Top Agy Rule" in agy_after
    assert "My custom trailing agy rule." in agy_after
    assert harnesses.OWNED_MD_MARKER not in agy_after
    assert "/old/bin/agent-memory" not in agy_after
    assert str(env.bin_path) in agy_after
    assert agy_after.count(harnesses.MD_BEGIN) == 1


def test_install_agy_fresh_file_allows_subsequent_user_edits_and_safe_uninstall(tmp_path: Path) -> None:
    env, _repo = _make_env(tmp_path)
    agy_md = env.home / ".gemini" / "config" / "AGENTS.md"

    # Fresh install creates managed block without whole-file ownership marker.
    rc, _msgs, errs = harnesses.install_harnesses(["agy"], env=env)
    assert rc == 0
    assert errs == []
    first = agy_md.read_text(encoding="utf-8")
    assert harnesses.MD_BEGIN in first
    assert harnesses.OWNED_MD_MARKER not in first

    # User adds personal rules later; reinstall must keep them.
    agy_md.write_text(first + "\n# My Custom Rules\nAlways write docstrings.\n", encoding="utf-8")
    env2 = harnesses.HarnessEnv(
        home=env.home,
        bin_path=env.home / "new-bin" / "agent-memory",
        date_tag=env.date_tag,
        check_binaries=False,
    )
    rc2, _msgs2, errs2 = harnesses.install_harnesses(["agy"], env=env2)
    assert rc2 == 0
    assert errs2 == []
    second = agy_md.read_text(encoding="utf-8")
    assert "# My Custom Rules" in second
    assert "Always write docstrings." in second
    assert str(env2.bin_path) in second

    # Uninstall removes only the managed block and preserves user rules.
    rc3, _msgs3, errs3 = harnesses.uninstall_harnesses(["agy"], env=env2)
    assert rc3 == 0
    assert errs3 == []
    assert agy_md.is_file()
    third = agy_md.read_text(encoding="utf-8")
    assert third == "# My Custom Rules\nAlways write docstrings.\n"


def test_uninstall_legacy_agy_preserves_user_additions(tmp_path: Path) -> None:
    env, _repo = _make_env(tmp_path)
    agy_md = env.home / ".gemini" / "config" / "AGENTS.md"
    agy_md.parent.mkdir(parents=True)
    agy_md.write_text(
        f"{harnesses.OWNED_MD_MARKER}\n"
        "# Shared Agent Memory (All Harnesses)\n\n"
        "Uses `/old/bin/agent-memory path`.\n"
        "- **Rules**: Full protocol: `~/.agents/AGENTS.md`.\n\n"
        "User rule added after legacy install.\n",
        encoding="utf-8",
    )

    rc, _msgs, errs = harnesses.uninstall_harnesses(["agy"], env=env)
    assert rc == 0
    assert errs == []
    assert agy_md.is_file()
    assert agy_md.read_text(encoding="utf-8") == "User rule added after legacy install.\n"


def test_upsert_md_ignores_headings_inside_fenced_code_blocks() -> None:
    existing = (
        "# User Header\n\n"
        "## Shared agent memory\n\n"
        "Legacy agent-memory instructions:\n"
        "```bash\n"
        "# bash comment\n"
        "## not a real heading\n"
        "agent-memory path\n"
        "```\n\n"
        "## User Footer\n\n"
        "Keep this section.\n"
    )
    updated = harnesses._upsert_md_managed_block(
        existing,
        "## Shared agent memory\n\nNew block.",
        legacy_rules=harnesses._CODEX_LEGACY_RULES,
    )
    assert "# User Header" in updated
    assert "## User Footer\n\nKeep this section." in updated
    assert "# bash comment" not in updated
    assert "New block." in updated


def test_partial_uninstall_keeps_shared_agents_md(tmp_path: Path) -> None:
    env, _repo = _make_env(tmp_path)
    harnesses.install_harnesses(list(harnesses.ALL_HARNESSES), env=env)

    rc, _msgs, errs = harnesses.uninstall_harnesses(["codex"], env=env)
    assert rc == 0
    assert errs == []
    assert not (env.home / ".codex" / "AGENTS.md").exists()
    shared_text = (env.home / ".agents" / "AGENTS.md").read_text(encoding="utf-8")
    assert harnesses.MD_BEGIN in shared_text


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

