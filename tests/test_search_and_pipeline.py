"""Tests for ranked/hybrid search, cloud privacy gate, 6-harness transcripts, extract, and semantic dream."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from agent_memory import core, dream_engine, extract, llm, search, transcripts


class FakeLLMRunner(llm.LLMRunner):
    """Deterministic in-memory LLMRunner for testing search expansion, extract, and dream."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        super().__init__({"provider": "openai_compat", "base_url": "http://localhost:11434/v1", "model": "local-test"})
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        redact: bool = True,
        timeout_s: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        self.calls.append((system_prompt, user_prompt))
        if not self.responses:
            raise llm.LLMError("no fake responses remaining")
        return self.responses.pop(0)


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("AGENT_MEMORY_HOME", raising=False)
    monkeypatch.delenv("AGENT_MEMORY_ALLOW_CLOUD", raising=False)

    repo = tmp_path / "demo-project"
    repo.mkdir()
    (repo / ".git").mkdir()
    return home, repo


def test_ranked_search_beats_origin_noise_and_supports_bilingual_aliases(
    isolated_env: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _home, repo = isolated_env
    root = core.project_root(str(repo))
    mdir = core.expected_memory_dir(root)

    # 10 unrelated files with `origin: opencode` in frontmatter
    for i in range(10):
        assert core.cmd_save(root, f"proj_noise_{i}.md", f"noise-{i}", f"Noise {i}", "project", f"Noise {i}", f"Body {i}\n") == 0
        p = mdir / f"proj_noise_{i}.md"
        p.write_text(p.read_text(encoding="utf-8").replace("metadata:\n", "metadata:\n  origin: opencode\n"), encoding="utf-8")

    # Actual OpenCode topic
    assert core.cmd_save(root, "project_opencode_bridge.md", "opencode-bridge", "OpenCode memory integration", "project", "OpenCode Bridge", "Details.\n") == 0

    # English technical note with Chinese alias
    assert (
        core.cmd_save(
            root,
            "feedback_css_layout.md",
            "css-layout",
            "Place sticky header outside scroll container",
            "feedback",
            "CSS sticky layout pattern",
            "Apply position: sticky on outer wrapper.\n",
            aliases=["吸顶布局", "stickyHeader"],
        )
        == 0
    )

    # Global note
    assert (
        core.cmd_save(
            root,
            "user_global_pref.md",
            "global-pref",
            "Global preference token zebra_global",
            "user",
            "Global Pref",
            "Cross-project rule.\n",
            scope="global",
        )
        == 0
    )
    capsys.readouterr()

    # 1. OpenCode query ranks actual OpenCode topic #1 despite 10 origin: opencode noise files
    res_oc = search.search_ranked(root, "OpenCode")
    assert res_oc["results"][0]["file"] == "project_opencode_bridge.md"

    # 2. Chinese query matches English note via bilingual alias
    res_zh = search.search_ranked(root, "吸顶布局")
    assert res_zh["results"][0]["file"] == "feedback_css_layout.md"

    # 3. Cross-scope finds global memory
    res_gl = search.search_ranked(root, "zebra_global", scope="all")
    assert res_gl["results"][0]["scope"] == "global"
    assert res_gl["results"][0]["file"] == "user_global_pref.md"


def test_search_semantic_expansion_and_cloud_privacy_gate(
    isolated_env: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _home, repo = isolated_env
    root = core.project_root(str(repo))

    # Save English-only note with NO Chinese aliases
    assert (
        core.cmd_save(
            root,
            "feedback_db_migrations.md",
            "db-migrations",
            "Run schema migrations inside a single atomic transaction",
            "feedback",
            "Database migration safety",
            "Always wrap DDL migrations in an explicit transaction with rollback.\n",
        )
        == 0
    )
    capsys.readouterr()

    # Pure lexical misses Chinese "数据库迁移"
    lex = search.search_ranked(root, "数据库迁移")
    assert lex["results"] == []

    # With semantic runner expanding "数据库迁移" -> "db-migrations", hits #1 and caches!
    fake = FakeLLMRunner([{"expanded_terms": ["database migration", "schema migrations"], "matched_files": ["feedback_db_migrations.md"]}])
    sem = search.search_ranked(root, "数据库迁移", semantic=True, runner=fake)
    assert sem["semantic_used"] is True
    assert sem["results"][0]["file"] == "feedback_db_migrations.md"
    assert len(fake.calls) == 1

    # Second call hits disk cache (no extra LLM call)
    sem2 = search.search_ranked(root, "数据库迁移", semantic=True, runner=fake)
    assert sem2["results"][0]["file"] == "feedback_db_migrations.md"
    assert len(fake.calls) == 1

    # Cloud privacy gate blocks Ollama :cloud and remote endpoints unless allow_cloud=True
    cloud_runner = llm.LLMRunner(
        {"provider": "openai_compat", "base_url": "http://localhost:11434/v1", "model": "deepseek-v4-pro:cloud"},
        allow_cloud=False,
    )
    with pytest.raises(llm.LLMError, match="allow_cloud"):
        cloud_runner.complete_json("sys", "user")


def test_transcript_readers_cover_all_six_harnesses(isolated_env: tuple[Path, Path]) -> None:
    home, repo = isolated_env
    root = core.project_root(str(repo))

    # 1. Claude
    cdir = home / ".claude" / "projects" / core.sanitize_path(str(root))
    cdir.mkdir(parents=True)
    (cdir / "sess-claude-1.jsonl").write_text(
        json.dumps({"type": "user", "message": {"content": "Please remember rule X"}}) + "\n"
        + json.dumps({"type": "assistant", "message": {"content": "Got it."}}) + "\n",
        encoding="utf-8",
    )

    # 2. Codex
    xdir = home / ".codex" / "sessions" / "2026" / "12" / "15"
    xdir.mkdir(parents=True)
    (xdir / "rollout-1.jsonl").write_text(
        json.dumps({"type": "session_meta", "payload": {"session_id": "codex-1", "cwd": str(root)}}) + "\n"
        + json.dumps({"type": "response_item", "payload": {"role": "user", "content": [{"type": "input_text", "text": "Codex prompt"}]}}) + "\n",
        encoding="utf-8",
    )

    # 3. OMP
    odir = home / ".omp" / "agent" / "sessions" / "-demo-project"
    odir.mkdir(parents=True)
    (odir / "omp-1.jsonl").write_text(
        json.dumps({"type": "session", "id": "omp-1", "cwd": str(root)}) + "\n"
        + json.dumps({"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "OMP prompt"}]}}) + "\n",
        encoding="utf-8",
    )

    # 4. Kiro
    kdir = home / ".kiro" / "sessions" / "hash1" / "sess_kiro-1"
    kdir.mkdir(parents=True)
    (kdir / "session.json").write_text(json.dumps({"id": "kiro-1", "workspacePaths": [str(root)]}), encoding="utf-8")
    (kdir / "messages.jsonl").write_text(
        json.dumps({"id": "m1", "payload": {"type": "user", "content": "Kiro prompt"}}) + "\n",
        encoding="utf-8",
    )

    # 5. AGY (+ an unrelated AGY conversation that only mentions root in user prose)
    adir = home / ".gemini" / "antigravity-cli" / "brain" / "agy-conv-1" / ".system_generated" / "logs"
    adir.mkdir(parents=True)
    (adir / "transcript.jsonl").write_text(
        json.dumps({"type": "SYSTEM_MESSAGE", "content": f"Workspace: {root}"}) + "\n"
        + json.dumps({"type": "USER_INPUT", "content": "<shared_agent_memory>old</shared_agent_memory>\nAgy prompt"}) + "\n",
        encoding="utf-8",
    )
    adir_other = home / ".gemini" / "antigravity-cli" / "brain" / "agy-other-conv" / ".system_generated" / "logs"
    adir_other.mkdir(parents=True)
    (adir_other / "transcript.jsonl").write_text(
        json.dumps({"type": "SYSTEM_MESSAGE", "content": "Workspace: /tmp/unrelated-project"}) + "\n"
        + json.dumps({"type": "USER_INPUT", "content": f"Compare with {root} please"}) + "\n",
        encoding="utf-8",
    )

    # 6. OpenCode SQLite
    oc_db = home / ".local" / "share" / "opencode" / "opencode.db"
    oc_db.parent.mkdir(parents=True)
    conn = sqlite3.connect(oc_db)
    conn.execute("CREATE TABLE session (id TEXT, directory TEXT, path TEXT, time_updated INTEGER)")
    conn.execute("CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT)")
    conn.execute("CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, time_created INTEGER, data TEXT)")
    now_ms = int(1_900_000_000_000)
    conn.execute("INSERT INTO session VALUES (?, ?, ?, ?)", ("oc-1", str(root), str(root), now_ms))
    conn.execute("INSERT INTO message VALUES (?, ?, ?, ?)", ("m1", "oc-1", now_ms, json.dumps({"role": "user"})))
    conn.execute("INSERT INTO part VALUES (?, ?, ?, ?, ?)", ("p1", "m1", "oc-1", now_ms, json.dumps({"type": "text", "text": "OpenCode prompt"})))
    conn.commit()
    conn.close()

    found = transcripts.list_recent_sessions(root, since_hours=24 * 365, limit=20, home=home)
    by_harness = {s.harness: s for s in found}
    assert set(by_harness.keys()) == {"claude", "codex", "omp", "kiro", "agy", "opencode"}

    # Verify injected memory block stripped in AGY and unrelated prose-mention AGY excluded
    agy_sessions = [s for s in found if s.harness == "agy"]
    assert [s.session_id for s in agy_sessions] == ["agy-conv-1"]
    agy_turns = transcripts.read_session_turns(by_harness["agy"])
    assert agy_turns[0].text.endswith("Agy prompt")
    assert "old" not in agy_turns[0].text

    # Verify targeted lookup by ID
    hit = transcripts.find_session_by_id(root, "session:codex/codex-1", home=home)
    assert hit is not None and hit.harness == "codex"


def test_extract_low_risk_auto_apply_and_feedback_hold(
    isolated_env: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    home, repo = isolated_env
    root = core.project_root(str(repo))
    cdir = home / ".claude" / "projects" / core.sanitize_path(str(root))
    cdir.mkdir(parents=True)
    (cdir / "sess-ext-1.jsonl").write_text(
        json.dumps({"type": "user", "message": {"content": "We switched build tool to uv and always prefer concise tables in reports." * 3}}) + "\n"
        + json.dumps({"type": "assistant", "message": {"content": "Understood, using uv and concise tables." * 3}}) + "\n",
        encoding="utf-8",
    )

    fake = FakeLLMRunner(
        [
            {
                "candidates": [
                    {
                        "file": "project_build_uv.md",
                        "name": "build-uv",
                        "title": "Project uses uv",
                        "description": "Build and test with uv",
                        "type": "project",
                        "aliases": ["构建工具"],
                        "content": "Run `uv run pytest` for tests.",
                        "confidence": 0.9,
                        "evidence_quote": "switched build tool to uv",
                    },
                    {
                        "file": "feedback_tables.md",
                        "name": "tables",
                        "title": "Concise tables",
                        "description": "Use concise tables in reports",
                        "type": "feedback",
                        "content": "Keep report tables short.",
                        "confidence": 0.9,
                        "evidence_quote": "prefer concise tables",
                    },
                ]
            }
        ]
    )

    res = extract.run_extract(root, harnesses=["claude"], auto_apply="low-risk", runner=fake, home=home)
    capsys.readouterr()
    assert res["ok"] is True
    assert res["applied"] == 1
    assert res["queued"] == 1
    mdir = core.expected_memory_dir(root)
    assert (mdir / "project_build_uv.md").is_file()
    assert not (mdir / "feedback_tables.md").exists()  # Held for review under low-risk!

    # Second run skips already-watermarked session (zero extra LLM calls)
    res2 = extract.run_extract(root, harnesses=["claude"], auto_apply="low-risk", runner=fake, home=home)
    assert res2["sessions_scanned"] == 0

    # create_only under low-risk never overwrites an existing file
    orig_body = (mdir / "project_build_uv.md").read_text(encoding="utf-8")
    (cdir / "ses_dup.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "message": {"role": "user", "content": "Mentioning memory_save in text is not a tool call." * 3}}),
                json.dumps({"type": "assistant", "message": {"role": "assistant", "content": "Acknowledged, using uv." * 3}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fake_dup = FakeLLMRunner(
        [
            {
                "candidates": [
                    {
                        "file": "project_build_uv.md",
                        "name": "build-uv",
                        "title": "Overwrite attempt",
                        "description": "Should be queued instead of overwriting",
                        "type": "project",
                        "content": "Overwritten content.",
                        "confidence": 0.95,
                        "evidence_quote": "using uv",
                    }
                ]
            }
        ]
    )
    res3 = extract.run_extract(root, harnesses=["claude"], auto_apply="low-risk", runner=fake_dup, home=home)
    capsys.readouterr()
    assert res3["ok"] is True
    assert res3["sessions_scanned"] == 1  # text mention did NOT suppress extraction
    assert res3["applied"] == 0
    assert res3["queued"] == 1
    assert (mdir / "project_build_uv.md").read_text(encoding="utf-8") == orig_body


def test_semantic_dream_apply_sha_conflict_and_rollback(
    isolated_env: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _home, repo = isolated_env
    root = core.project_root(str(repo))
    mdir = core.expected_memory_dir(root)

    assert (
        core.cmd_save(
            root,
            "project_status.md",
            "project-status",
            "2026-01-01 old summary",
            "project",
            "Project Status",
            "Initial state.\n\n## 2026-06-01 update\nUpgraded to v2.\n",
        )
        == 0
    )
    capsys.readouterr()

    fake = FakeLLMRunner(
        [
            {
                "summary": "Sync stale description and add bilingual alias.",
                "actions": [
                    {
                        "action": "sync_description",
                        "file": "project_status.md",
                        "description": "2026-06-01 upgraded to v2",
                        "rationale": "Body has newer 2026-06-01 update section.",
                    },
                    {
                        "action": "add_aliases",
                        "file": "project_status.md",
                        "aliases": ["项目状态"],
                        "rationale": "Enable Chinese search.",
                    },
                ],
            }
        ]
    )

    res = dream_engine.run_semantic_dream(root, auto_apply="none", runner=fake)
    assert res["ok"] is True
    assert res["actions_proposed"] == 2
    prop_path = Path(res["proposal_path"])

    # Simulate concurrent native edit before apply -> SHA mismatch skips cleanly
    orig = (mdir / "project_status.md").read_text(encoding="utf-8")
    (mdir / "project_status.md").write_text(orig + "\nConcurrent edit.\n", encoding="utf-8")
    conflict_res = dream_engine.apply_proposal(root, prop_path, policy="low-risk")
    assert conflict_res["ok"] is True
    assert conflict_res["applied"] == []
    assert conflict_res["skipped"][0]["reason"] == "concurrent_modification_sha_mismatch"

    # Restore original and apply BOTH chained actions on the same file cleanly
    (mdir / "project_status.md").write_text(orig, encoding="utf-8")

    ok_res = dream_engine.apply_proposal(root, prop_path, policy="low-risk")
    capsys.readouterr()
    assert ok_res["ok"] is True
    assert len(ok_res["applied"]) == 2
    snap_id = ok_res["snapshot_id"]
    assert "upgraded to v2" in (mdir / "MEMORY.md").read_text(encoding="utf-8")
    assert "项目状态" in (mdir / "project_status.md").read_text(encoding="utf-8")

    # Rollback restores pre-apply state cleanly
    rb = dream_engine.rollback_snapshot(root, snap_id)
    assert rb["ok"] is True
    assert "2026-01-01 old summary" in (mdir / "MEMORY.md").read_text(encoding="utf-8")

    # Apply rejects reserved MEMORY.md target and requires explicit approved: true under policy="approved"
    bad_prop = prop_path.parent / "bad_proposal.json"
    bad_prop.write_text(
        json.dumps(
            {
                "proposal_id": "bad",
                "file_hashes": {},
                "actions": [
                    {"action": "add_aliases", "file": "MEMORY.md", "aliases": ["evil"], "risk": "low-risk", "approved": True},
                    {"action": "move_to_cold", "file": "project_status.md", "risk": "review"},
                ],
            }
        ),
        encoding="utf-8",
    )
    bad_res = dream_engine.apply_proposal(root, bad_prop, policy="approved")
    assert bad_res["applied"] == []
    reasons = {s["reason"] for s in bad_res["skipped"]}
    assert "invalid_memory_name" in reasons
    assert "not_explicitly_approved" in reasons

    # Model-generated approved=True is stripped; low-risk cannot demote pinned memory;
    # rollback rejects path traversal and preserves newer global memory by default.
    assert (
        core.cmd_save(
            root,
            "project_pinned_guard.md",
            "pinned-guard",
            "Pinned guard note",
            "project",
            "Pinned Guard",
            "Must stay pinned under low-risk.\n",
            pinned=True,
        )
        == 0
    )
    assert (
        core.cmd_save(
            root,
            "user_global_pref.md",
            "global-pref",
            "Initial global pref",
            "user",
            "Global Pref",
            "Initial global value.\n",
            scope="global",
        )
        == 0
    )
    capsys.readouterr()

    adv_fake = FakeLLMRunner(
        [
            {
                "summary": "Adversarial self-approval + unpin attempt",
                "actions": [
                    {
                        "action": "update_topic",
                        "file": "project_pinned_guard.md",
                        "content": "Hijacked body",
                        "approved": True,
                        "rationale": "Self-approved by model",
                    },
                    {
                        "action": "demote_from_index",
                        "file": "project_pinned_guard.md",
                        "rationale": "Try to unpin explicitly pinned file",
                    },
                ],
            }
        ]
    )
    adv_res = dream_engine.run_semantic_dream(root, auto_apply="none", runner=adv_fake)
    adv_prop = Path(adv_res["proposal_path"])
    adv_data = json.loads(adv_prop.read_text(encoding="utf-8"))
    assert all("approved" not in a for a in adv_data["actions"])
    assert adv_data["actions"][1]["risk"] == "review"

    app_res = dream_engine.apply_proposal(root, adv_prop, policy="approved")
    assert app_res["applied"] == []
    low_res = dream_engine.apply_proposal(root, adv_prop, policy="low-risk")
    assert low_res["applied"] == []
    assert core.is_pinned(mdir, "project_pinned_guard.md") is True

    # Rollback rejects traversal snapshot_id and preserves newer global edits by default
    assert dream_engine.rollback_snapshot(root, "../escape")["ok"] is False
    g_snap = dream_engine.create_external_snapshot(root, label="before-global-edit", include_global=True)
    assert (
        core.cmd_save(
            root,
            "user_global_pref.md",
            "global-pref",
            "Updated global pref",
            "user",
            "Global Pref",
            "Newer global value written by another project.\n",
            scope="global",
        )
        == 0
    )
    capsys.readouterr()
    rb_proj = dream_engine.rollback_snapshot(root, g_snap.name)
    assert rb_proj["ok"] is True
    assert "Newer global value" in (core.global_memory_dir() / "user_global_pref.md").read_text(encoding="utf-8")
