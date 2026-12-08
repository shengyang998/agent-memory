"""Tests for agent_memory.core store operations."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from agent_memory import core


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("AGENT_MEMORY_HOME", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_PROJECT_DIR_NAME", raising=False)

    repo = tmp_path / "demo-project"
    repo.mkdir()
    (repo / ".git").mkdir()
    return home, repo


def test_sanitize_path_matches_djb2_rule() -> None:
    assert core.sanitize_path("/tmp/demo_repo") == "-tmp-demo-repo"
    assert core.sanitize_path("/Users/alice/my project") == "-Users-alice-my-project"

    long_path = "/" + "/".join(["segment"] * 40)
    sanitized = core.sanitize_path(long_path)
    prefix, suffix = sanitized.rsplit("-", 1)
    assert core.utf16_units(prefix) == core.MAX_SANITIZED_LENGTH
    assert suffix == core.simple_hash(long_path)


def test_worktree_resolves_to_main_checkout(tmp_path: Path) -> None:
    main_repo = tmp_path / "main-repo"
    main_repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=main_repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=main_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=main_repo, check=True)
    (main_repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=main_repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=main_repo, check=True)

    wt_dir = tmp_path / "linked-wt"
    subprocess.run(
        ["git", "worktree", "add", "-q", "-b", "feature", str(wt_dir)],
        cwd=main_repo,
        check=True,
    )

    assert core.project_root(str(wt_dir)) == core.project_root(str(main_repo))
    assert core.expected_memory_dir(core.project_root(str(wt_dir))) == core.expected_memory_dir(
        core.project_root(str(main_repo))
    )


def test_save_show_search_check_sync_roundtrip(
    isolated_env: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _home, repo = isolated_env
    root = core.project_root(str(repo))

    rc = core.cmd_save(
        root,
        file_name="feedback_testing.md",
        name="feedback-testing",
        description="Always run integration tests against real files",
        kind="feedback",
        title="Run real integration tests",
        content="Prefer end-to-end tests over mocks.\n",
        source="owner: explicit",
    )
    assert rc == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved["catalog"] == "index"
    assert saved["updated"] is False

    # Updating preserves unknown frontmatter fields.
    topic_path = Path(saved["file"])
    raw = topic_path.read_text(encoding="utf-8")
    topic_path.write_text(raw.replace("metadata:\n", "custom_tag: keepme\nmetadata:\n"), encoding="utf-8")

    rc = core.cmd_save(
        root,
        file_name="feedback_testing.md",
        name="feedback-testing",
        description="Updated summary for integration tests",
        kind="feedback",
        title="Run real integration tests",
        content="Prefer end-to-end tests with temporary directories.\n",
        source="owner: updated",
    )
    assert rc == 0
    capsys.readouterr()
    updated_raw = topic_path.read_text(encoding="utf-8")
    assert 'custom_tag: "keepme"' in updated_raw
    assert 'source: "owner: updated"' in updated_raw

    # Show
    assert core.cmd_show(root, "feedback_testing.md") == 0
    shown = capsys.readouterr().out
    assert "temporary directories" in shown

    # Search
    assert core.cmd_search(root, "temporary directories") == 0
    found = capsys.readouterr().out
    assert "feedback_testing.md" in found

    # Check & Sync
    assert core.cmd_check(root) == 0
    health = json.loads(capsys.readouterr().out)
    assert health["ok"] is True
    assert health["links"]["index"] == 1

    assert core.cmd_sync(root) == 0
    sync_out = capsys.readouterr().out
    assert "synced" in sync_out
    cache = core.cache_dir(root)
    assert (cache / "digest.md").is_file()
    assert (cache / "health.json").is_file()


def test_save_rejects_path_traversal_and_reserved_names(
    isolated_env: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _home, repo = isolated_env
    root = core.project_root(str(repo))

    for bad in ("../escape.md", "/abs/path.md", "MEMORY.md", "MEMORY-archive.md", "no_ext.txt", ".hidden.md"):
        rc = core.cmd_save(root, bad, "slug", "desc", "project", None, "body")
        assert rc == 2
        capsys.readouterr()


def test_reconcile_restores_orphans_and_deduplicates(isolated_env: tuple[Path, Path]) -> None:
    _home, repo = isolated_env
    root = core.project_root(str(repo))
    mdir = core.expected_memory_dir(root)
    mdir.mkdir(parents=True, exist_ok=True)

    (mdir / "note_a.md").write_text(
        "---\nname: note-a\ndescription: Note A\nmetadata:\n  type: project\n---\n\nBody A\n",
        encoding="utf-8",
    )
    (mdir / "orphan.md").write_text(
        "---\nname: orphan\ndescription: Unindexed note\nmetadata:\n  type: project\n---\n\nBody O\n",
        encoding="utf-8",
    )
    (mdir / "MEMORY.md").write_text(
        "# Memory\n\n## Project\n"
        "- [Note A](note_a.md) — first copy\n"
        "- [Note A dup](note_a.md) — duplicate copy\n",
        encoding="utf-8",
    )
    (mdir / "MEMORY-archive.md").write_text(
        "# Archive\n\n- [Gone](deleted.md) — stale pointer\n",
        encoding="utf-8",
    )

    removed_archive = core.reconcile_archive(mdir)
    added_orphans = core.reconcile_orphans(mdir)
    dup_removed, _dup_changed = core.reconcile_index_duplicates(mdir)

    assert removed_archive == 1
    assert added_orphans == 1
    assert dup_removed == 1

    data, text, err = core.read_index(root)
    assert err is None and data is not None and text is not None
    health = core.compute_health(root, mdir, data, text)
    assert health["ok"] is True


def test_compact_and_cold_storage_keep_cold_searchable(
    isolated_env: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _home, repo = isolated_env
    root = core.project_root(str(repo))
    mdir = core.expected_memory_dir(root)
    mdir.mkdir(parents=True, exist_ok=True)

    # Create a feedback note + 210 project notes to trigger compact and cold storage.
    now = time.time()
    (mdir / "feedback_keep.md").write_text(
        "---\nname: keep\ndescription: Keep pinned\nmetadata:\n  type: feedback\n---\n\nAlways keep.\n",
        encoding="utf-8",
    )
    lines = ["# Memory", "", "## Feedback", "- [Keep](feedback_keep.md) — Always keep.", "", "## Project"]
    for i in range(210):
        fname = f"proj_{i:03d}.md"
        p = mdir / fname
        p.write_text(
            f"---\nname: proj-{i:03d}\ndescription: Project item {i:03d}\n"
            f"metadata:\n  type: project\n---\n\nUnique token needle_{i:03d}.\n",
            encoding="utf-8",
        )
        ts = now - (300 - i) * 60
        os.utime(p, (ts, ts))
        lines.append(f"- [Project {i:03d}]({fname}) — {'x' * 95} item {i:03d}")
    (mdir / "MEMORY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Dry run does not mutate
    assert core.compact_index(root, write=False) == 0
    assert not (mdir / "MEMORY-archive.md").exists()
    capsys.readouterr()

    # Apply compact
    assert core.compact_index(root, write=True) == 0
    capsys.readouterr()
    assert (mdir / "MEMORY-archive.md").is_file()
    compacted = (mdir / "MEMORY.md").read_text(encoding="utf-8")
    assert len(compacted.splitlines()) <= core.ENTRYPOINT_LINES
    assert core.utf16_units(compacted) <= core.COMPACT_TARGET_UNITS
    assert "feedback_keep.md" in compacted

    # Apply cold storage so hot file count drops to MAX_MEMORY_FILES (200)
    assert core.cold_store(root, write=True) == 0
    capsys.readouterr()

    assert (mdir / "proj_000.md.off").is_file()
    assert not (mdir / "proj_000.md").exists()

    # show falls back to .md.off and search still finds cold bodies
    assert core.cmd_show(root, "proj_000.md") == 0
    assert "needle_000" in capsys.readouterr().out

    assert core.cmd_search(root, "needle_000") == 0
    assert "proj_000.md.off" in capsys.readouterr().out

    # Health is completely clean
    data, text, err = core.read_index(root)
    assert err is None and data is not None and text is not None
    health = core.compute_health(root, mdir, data, text)
    assert health["ok"] is True
    assert health["files"]["over_limit"] is False
    assert health["files"]["cold"] > 0


def test_dream_report_is_read_only_and_flags_issues(
    isolated_env: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _home, repo = isolated_env
    root = core.project_root(str(repo))
    mdir = core.expected_memory_dir(root)
    mdir.mkdir(parents=True, exist_ok=True)

    (mdir / "old_feedback.md").write_text(
        "---\nname: old-fb\ndescription: Old note\nmetadata:\n  type: feedback\n  modified: 2025-01-01\n---\n\n"
        "Currently check `src/nonexistent_module.py`.\n",
        encoding="utf-8",
    )
    (mdir / "MEMORY.md").write_text(
        "# Memory\n\n## Feedback\n- [Old](old_feedback.md) — Old note\n",
        encoding="utf-8",
    )

    before = (mdir / "old_feedback.md").read_text(encoding="utf-8")
    assert core.dream_report(root, days=30, limit=10) == 0
    out = capsys.readouterr().out

    assert "old_feedback.md" in out
    assert "src/nonexistent_module.py" in out
    assert "Feedback/user notes without provenance (1)" in out
    assert (mdir / "old_feedback.md").read_text(encoding="utf-8") == before


def test_guard_overrides_rejects_mismatched_settings(
    isolated_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _home, repo = isolated_env
    root = core.project_root(str(repo))

    monkeypatch.setenv("CLAUDE_CODE_PROJECT_DIR_NAME", "custom-name")
    with pytest.raises(SystemExit):
        core.guard_overrides(root)
    monkeypatch.delenv("CLAUDE_CODE_PROJECT_DIR_NAME")

    settings_dir = repo / ".claude"
    settings_dir.mkdir()
    (settings_dir / "settings.json").write_text(
        json.dumps({"autoMemoryDirectory": "/tmp/somewhere-else"}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        core.guard_overrides(root)
