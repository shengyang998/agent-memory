"""Tests for cross-harness installation, status inspection, and uninstallation."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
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


def test_install_and_uninstall_preserve_dotfiles_symlinks_and_permissions(tmp_path: Path) -> None:
    env, _repo = _make_env(tmp_path)
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()

    # 1. Absolute symlink (~/.agents/AGENTS.md -> dotfiles/shared.md)
    real_shared = dotfiles / "shared.md"
    real_shared.write_text("# Dotfiles Shared\n\nKeep diffs small.\n", encoding="utf-8")
    real_shared.chmod(0o644)
    shared_link = env.home / ".agents" / "AGENTS.md"
    shared_link.parent.mkdir(parents=True)
    shared_link.symlink_to(real_shared)

    # 2. Relative symlink (~/.codex/AGENTS.md -> ../../dotfiles/codex.md)
    real_codex = dotfiles / "codex.md"
    real_codex.write_text("# Dotfiles Codex\n\nExplain concisely.\n", encoding="utf-8")
    real_codex.chmod(0o640)
    codex_link = env.home / ".codex" / "AGENTS.md"
    codex_link.parent.mkdir(parents=True)
    rel_codex = os.path.relpath(real_codex, codex_link.parent)
    codex_link.symlink_to(rel_codex)

    # 3. Chained symlink (~/.codex/config.toml -> intermediate -> dotfiles/config.toml)
    real_toml = dotfiles / "config.toml"
    real_toml.write_text('model = "gpt-5"\n', encoding="utf-8")
    real_toml.chmod(0o644)
    mid_toml = tmp_path / "mid-config.toml"
    mid_toml.symlink_to(real_toml)
    toml_link = env.home / ".codex" / "config.toml"
    toml_link.symlink_to(mid_toml)

    # 4. Symlinked MCP JSON and CLAUDE.md
    real_mcp = dotfiles / "agy-mcp.json"
    real_mcp.write_text(
        json.dumps({"mcpServers": {"keep-me": {"command": "/bin/true", "args": []}}}) + "\n",
        encoding="utf-8",
    )
    real_mcp.chmod(0o644)
    mcp_link = env.home / ".gemini" / "config" / "mcp_config.json"
    mcp_link.parent.mkdir(parents=True)
    mcp_link.symlink_to(real_mcp)

    real_claude = dotfiles / "CLAUDE.md"
    real_claude.write_text("# Claude Dotfiles\n", encoding="utf-8")
    real_claude.chmod(0o644)
    claude_link = env.home / ".claude" / "CLAUDE.md"
    claude_link.parent.mkdir(parents=True)
    claude_link.symlink_to(real_claude)

    # Install
    rc, _msgs, errs = harnesses.install_harnesses(["claude", "codex", "agy"], env=env)
    assert rc == 0
    assert errs == []

    # Every symlink must still be a symlink with its original link target unchanged
    assert shared_link.is_symlink() and os.readlink(shared_link) == str(real_shared)
    assert codex_link.is_symlink() and os.readlink(codex_link) == rel_codex
    assert toml_link.is_symlink() and os.readlink(toml_link) == str(mid_toml)
    assert mid_toml.is_symlink() and os.readlink(mid_toml) == str(real_toml)
    assert mcp_link.is_symlink() and os.readlink(mcp_link) == str(real_mcp)
    assert claude_link.is_symlink() and os.readlink(claude_link) == str(real_claude)

    # Target files received managed content while preserving user settings and modes
    assert "Keep diffs small." in real_shared.read_text(encoding="utf-8")
    assert harnesses.MD_BEGIN in real_shared.read_text(encoding="utf-8")
    assert stat.S_IMODE(real_shared.stat().st_mode) == 0o644

    assert "Explain concisely." in real_codex.read_text(encoding="utf-8")
    assert harnesses.MD_BEGIN in real_codex.read_text(encoding="utf-8")
    assert stat.S_IMODE(real_codex.stat().st_mode) == 0o640

    assert 'model = "gpt-5"' in real_toml.read_text(encoding="utf-8")
    assert harnesses.TOML_BEGIN in real_toml.read_text(encoding="utf-8")
    assert stat.S_IMODE(real_toml.stat().st_mode) == 0o644

    mcp_data = json.loads(real_mcp.read_text(encoding="utf-8"))
    assert "keep-me" in mcp_data["mcpServers"]
    assert "agent-memory" in mcp_data["mcpServers"]

    assert "@~/.agents/AGENTS.md" in real_claude.read_text(encoding="utf-8")
    assert "# Claude Dotfiles" in real_claude.read_text(encoding="utf-8")

    # Backups live alongside the symlink, not inside the user's dotfiles repo
    assert not any(p.name.endswith(f".bak.pre-agent-memory-install-{env.date_tag}") for p in dotfiles.iterdir())
    assert (codex_link.parent / f"AGENTS.md.bak.pre-agent-memory-install-{env.date_tag}").is_file()

    # Re-install is idempotent
    rc2, msgs2, errs2 = harnesses.install_harnesses(["claude", "codex", "agy"], env=env)
    assert rc2 == 0
    assert errs2 == []
    assert all(m.startswith(("unchanged:", "verified:")) for m in msgs2)

    # Uninstall preserves all symlinks and user settings
    rc3, _msgs3, errs3 = harnesses.uninstall_harnesses(list(harnesses.ALL_HARNESSES), env=env)
    assert rc3 == 0
    assert errs3 == []
    assert shared_link.is_symlink() and codex_link.is_symlink() and toml_link.is_symlink() and mcp_link.is_symlink()
    assert real_shared.read_text(encoding="utf-8") == "# Dotfiles Shared\n\nKeep diffs small.\n"
    assert real_codex.read_text(encoding="utf-8") == "# Dotfiles Codex\n\nExplain concisely.\n"
    assert harnesses.TOML_BEGIN not in real_toml.read_text(encoding="utf-8")
    assert 'model = "gpt-5"' in real_toml.read_text(encoding="utf-8")
    mcp_after = json.loads(real_mcp.read_text(encoding="utf-8"))
    assert "keep-me" in mcp_after["mcpServers"]
    assert "agent-memory" not in mcp_after["mcpServers"]


def test_all_harnesses_symlinked_to_single_shared_agents_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, repo = _make_env(tmp_path)
    monkeypatch.setenv("HOME", str(env.home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("AGENT_MEMORY_HOME", raising=False)

    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    single_md = dotfiles / "AGENTS.md"
    single_md.write_text("# Unified User Rules\n\nKeep code clean.\n", encoding="utf-8")

    links = [
        env.home / ".agents" / "AGENTS.md",
        env.home / ".claude" / "CLAUDE.md",
        env.home / ".config" / "opencode" / "AGENTS.md",
        env.home / ".codex" / "AGENTS.md",
        env.home / ".gemini" / "config" / "AGENTS.md",
    ]
    for link in links:
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(single_md)

    (env.home / ".config" / "opencode" / "opencode.json").write_text("{}", encoding="utf-8")

    # Install all harnesses: must write ONE managed block without self-import or thrashing
    rc, _msgs, errs = harnesses.install_harnesses(list(harnesses.ALL_HARNESSES), env=env)
    assert rc == 0
    assert errs == []
    for link in links:
        assert link.is_symlink() and link.resolve() == single_md.resolve()

    content = single_md.read_text(encoding="utf-8")
    assert "# Unified User Rules\n\nKeep code clean." in content
    assert content.count(harnesses.MD_BEGIN) == 1
    assert content.count(harnesses.MD_END) == 1
    assert "## Shared agent memory (all harnesses)" in content
    assert "@~/.agents/AGENTS.md" not in content  # No self-import loop in CLAUDE.md

    # Second install must be completely idempotent (no thrashing across harnesses)
    rc2, msgs2, errs2 = harnesses.install_harnesses(list(harnesses.ALL_HARNESSES), env=env)
    assert rc2 == 0
    assert errs2 == []
    assert all(m.startswith(("unchanged:", "verified:")) for m in msgs2)

    # Status reports all 6 harnesses SHARED (including Claude without @import)
    report = harnesses.inspect_harnesses(core, core.project_root(str(repo)), env=env)
    assert report["ok"] is True
    assert all(item["instructions"] is True for item in report["harnesses"])

    # Partial uninstall of codex must NOT strip the shared managed block used by other harnesses
    rc3, msgs3, errs3 = harnesses.uninstall_harnesses(["codex"], env=env)
    assert rc3 == 0
    assert errs3 == []
    assert any("target shared with remaining harness" in m for m in msgs3)
    assert harnesses.MD_BEGIN in single_md.read_text(encoding="utf-8")
    assert all(link.is_symlink() for link in links)

    # Full uninstall removes the managed block cleanly while keeping user content and all symlinks
    rc4, _msgs4, errs4 = harnesses.uninstall_harnesses(list(harnesses.ALL_HARNESSES), env=env)
    assert rc4 == 0
    assert errs4 == []
    assert single_md.read_text(encoding="utf-8") == "# Unified User Rules\n\nKeep code clean.\n"
    assert all(link.is_symlink() for link in links)


def test_two_harnesses_sharing_non_shared_symlink_target(tmp_path: Path) -> None:
    env, _repo = _make_env(tmp_path)
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    pair_md = dotfiles / "codex-and-agy.md"
    pair_md.write_text("# Shared Codex + Agy Rules\n", encoding="utf-8")

    codex_link = env.home / ".codex" / "AGENTS.md"
    codex_link.parent.mkdir(parents=True)
    codex_link.symlink_to(pair_md)

    agy_link = env.home / ".gemini" / "config" / "AGENTS.md"
    agy_link.parent.mkdir(parents=True)
    agy_link.symlink_to(pair_md)

    # Dry-run should only plan to update the shared target once
    rc_dry, msgs_dry, errs_dry = harnesses.install_harnesses(["codex", "agy"], env=env, dry_run=True)
    assert rc_dry == 0
    assert errs_dry == []
    assert sum(1 for m in msgs_dry if m.startswith("would update:") and "AGENTS.md" in m) == 1
    assert pair_md.read_text(encoding="utf-8") == "# Shared Codex + Agy Rules\n"

    # Real install writes all-harnesses block once; separate re-installs never thrash
    rc, _msgs, errs = harnesses.install_harnesses(["codex", "agy"], env=env)
    assert rc == 0
    assert errs == []
    text = pair_md.read_text(encoding="utf-8")
    assert "# Shared Codex + Agy Rules" in text
    assert "## Shared agent memory (all harnesses)" in text
    assert text.count(harnesses.MD_BEGIN) == 1
    assert codex_link.is_symlink() and agy_link.is_symlink()

    rc_c, msgs_c, errs_c = harnesses.install_harnesses(["codex"], env=env)
    assert rc_c == 0 and errs_c == []
    assert all(m.startswith("unchanged:") for m in msgs_c)

    rc_a, msgs_a, errs_a = harnesses.install_harnesses(["agy"], env=env)
    assert rc_a == 0 and errs_a == []
    assert all(m.startswith("unchanged:") for m in msgs_a)

    # Partial uninstall of codex keeps the block because agy still shares the target
    rc_u1, _msgs_u1, errs_u1 = harnesses.uninstall_harnesses(["codex"], env=env)
    assert rc_u1 == 0 and errs_u1 == []
    assert harnesses.MD_BEGIN in pair_md.read_text(encoding="utf-8")

    # Uninstalling both codex and agy cleans the managed block and keeps both symlinks
    rc_u2, _msgs_u2, errs_u2 = harnesses.uninstall_harnesses(["codex", "agy"], env=env)
    assert rc_u2 == 0 and errs_u2 == []
    assert pair_md.read_text(encoding="utf-8") == "# Shared Codex + Agy Rules\n"
    assert codex_link.is_symlink() and agy_link.is_symlink()


def test_dangling_symlink_creates_target_and_uninstall_keeps_symlink(tmp_path: Path) -> None:
    env, _repo = _make_env(tmp_path)
    missing_target = tmp_path / "dotfiles" / "nested" / "codex-agents.md"
    codex_link = env.home / ".codex" / "AGENTS.md"
    codex_link.parent.mkdir(parents=True)
    codex_link.symlink_to(missing_target)

    # Install creates the target through the dangling symlink without replacing the link
    rc, _msgs, errs = harnesses.install_harnesses(["codex"], env=env)
    assert rc == 0
    assert errs == []
    assert codex_link.is_symlink()
    assert missing_target.is_file()
    assert harnesses.MD_BEGIN in missing_target.read_text(encoding="utf-8")

    # Uninstall clears the managed block from the target without deleting the user's symlink
    rc2, _msgs2, errs2 = harnesses.uninstall_harnesses(["codex"], env=env)
    assert rc2 == 0
    assert errs2 == []
    assert codex_link.is_symlink()
    assert missing_target.is_file()
    assert missing_target.read_text(encoding="utf-8") == ""


def test_symlink_loop_directory_target_and_readonly_target_fail_safely(tmp_path: Path) -> None:
    env, _repo = _make_env(tmp_path)

    # 1. Symlink loop
    codex_dir = env.home / ".codex"
    codex_dir.mkdir(parents=True)
    loop_a = codex_dir / "AGENTS.md"
    loop_b = codex_dir / "loop.md"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    rc_loop, _msgs_loop, errs_loop = harnesses.install_harnesses(["codex"], env=env)
    assert rc_loop == 1
    assert any("cannot resolve path" in e for e in errs_loop)
    assert loop_a.is_symlink() and os.readlink(loop_a) == str(loop_b)

    # 2. Symlink pointing to a directory
    target_dir = tmp_path / "not-a-file"
    target_dir.mkdir()
    agy_dir = env.home / ".gemini" / "config"
    agy_dir.mkdir(parents=True)
    agy_link = agy_dir / "AGENTS.md"
    agy_link.symlink_to(target_dir)

    rc_dir, _msgs_dir, errs_dir = harnesses.install_harnesses(["agy"], env=env)
    assert rc_dir == 1
    assert any("found a directory" in e for e in errs_dir)
    assert agy_link.is_symlink() and target_dir.is_dir()

    # 3. Read-only symlink target (e.g. Nix store / immutable dotfiles)
    ro_dir = tmp_path / "ro-store"
    ro_dir.mkdir()
    ro_file = ro_dir / "AGENTS.md"
    ro_file.write_text("# Managed by Nix\n", encoding="utf-8")
    oc_dir = env.home / ".config" / "opencode"
    oc_dir.mkdir(parents=True)
    oc_link = oc_dir / "AGENTS.md"
    oc_link.symlink_to(ro_file)
    ro_file.chmod(0o444)
    ro_dir.chmod(0o555)
    try:
        rc_ro, _msgs_ro, errs_ro = harnesses.install_harnesses(["opencode"], env=env)
        assert rc_ro == 1
        assert errs_ro
        assert oc_link.is_symlink() and os.readlink(oc_link) == str(ro_file)
        assert ro_file.read_text(encoding="utf-8") == "# Managed by Nix\n"
    finally:
        ro_dir.chmod(0o755)
        ro_file.chmod(0o644)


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



def test_session_instructions_and_omp_blocks():
    binary = Path("agent-memory")
    for render in (harnesses.render_shared_agents_block, harnesses.render_codex_block,
                   harnesses.render_opencode_block, harnesses.render_kiro_steering_md,
                   harnesses.render_agy_block):
        text = render(binary)
        for name in ("memory_sessions", "memory_session_show", "sessions", "session-show"):
            assert name in text
    ts = harnesses.render_omp_extension_ts(binary)
    assert "global_agent_memory|shared_agent_memory|recent_agent_sessions" in ts
    assert r'text.replace(BLOCKS, "\n")' in ts
    assert "recent_cache_path" in ts and "recentMtime(cache.recentPath)" in ts


def test_omp_extension_runtime(tmp_path, monkeypatch):
    import shutil

    node = shutil.which("node")
    if not node:
        pytest.skip("node is unavailable")
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("CLAUDE_CONFIG_DIR", "AGENT_MEMORY_HOME", "AGENT_MEMORY_CONFIG"):
        monkeypatch.delenv(key, raising=False)
    root = tmp_path / "project"
    (root / ".git").mkdir(parents=True)
    folder = core.expected_memory_dir(root).parent
    folder.mkdir(parents=True)
    for sid in ("first", "second"):
        (folder / f"{sid}.jsonl").write_text(json.dumps(
            {"cwd": str(root), "type": "user", "content": f"prompt from {sid}"}))
    config = core.shared_home() / "config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text('{"hook":{"recent_sessions":2}}')
    binary = tmp_path / "run-hook"
    binary.write_text(f"""#!{sys.executable}
import io, json, sys
from pathlib import Path
from agent_memory.cli import main
payload = sys.stdin.read()
with Path("calls").open("a") as f:
    f.write(json.loads(payload)["session_id"] + "\\n")
sys.stdin = io.StringIO(payload)
sys.exit(main())
""")
    binary.chmod(0o700)
    module = tmp_path / "extension.mts"
    module.write_text(harnesses.render_omp_extension_ts(binary))
    script = tmp_path / "exercise.mjs"
    script.write_text(r"""
import install from './extension.mts';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
const [python, cache, config] = process.argv.slice(2);
let before;
install({on: (event, handler) => { assert.equal(event, "before_agent_start"); before = handler; }});
const prompt = "A<global_agent_memory>STALE_BLOCK</global_agent_memory>B" +
               "<shared_agent_memory>STALE_BLOCK</shared_agent_memory>C" +
               "<recent_agent_sessions>STALE_BLOCK</recent_agent_sessions>D";
let now = Date.now();
Date.now = () => now;
async function run(sessionId) {
    const out = await before({systemPrompt: prompt}, {cwd: process.cwd(), sessionId});
    assert.ok(out.systemPrompt.startsWith("A\nB\nC\nD\n\n"));
    assert.ok(!out.systemPrompt.includes("STALE_BLOCK"));
    return out.systemPrompt;
}
const first = await run("first");
assert.ok(first.includes("prompt from second") && !first.includes("prompt from first"));
assert.equal(await run("first"), first);
const second = await run("second");
assert.ok(second.includes("prompt from first") && !second.includes("prompt from second"));
function stamp(offset) {
    execFileSync(python, ["-c", "import os,sys; os.utime(sys.argv[1], ns=(int(sys.argv[2]),)*2)",
                         cache, String(1800000000000000000n + offset)]);
}
stamp(0n);
await run("second");
stamp(1n);
await run("second");
writeFileSync(config, '{"hook":{"recent_sessions":0}}');
now += 599999;
assert.equal(await run("second"), second);
now++;
assert.ok(!(await run("second")).includes("<recent_agent_sessions"));
assert.equal(readFileSync("calls", "utf8"), "first\nsecond\nsecond\nsecond\nsecond\n");
""")
    subprocess.run([node, script, sys.executable, core.cache_dir(root) / "recent-sessions.json", config],
                   cwd=root, check=True, timeout=20)
