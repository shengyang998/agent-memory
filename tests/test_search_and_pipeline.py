"""Tests for ranked/hybrid search, cloud privacy gate, 6-harness transcripts, extract, and semantic dream."""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from agent_memory import core, dream_engine, extract, llm, search, security, transcripts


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
        json.dumps({"cwd": str(root), "type": "user", "message": {"content": "Please remember rule X"}}) + "\n"
        + json.dumps({"cwd": str(root), "type": "assistant", "message": {"content": "Got it."}}) + "\n",
        encoding="utf-8",
    )

    # 2. Codex
    xdir = home / ".codex" / "sessions" / date.today().strftime("%Y/%m/%d")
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
        json.dumps({"cwd": str(root), "type": "user", "message": {"content": "We switched build tool to uv and always prefer concise tables in reports. Run uv run pytest." * 3}}) + "\n"
        + json.dumps({"cwd": str(root), "type": "assistant", "message": {"content": "Understood, using uv and concise tables." * 3}}) + "\n",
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
                json.dumps({"cwd": str(root), "type": "user", "message": {"role": "user", "content": "Mentioning memory_save in text is not a tool call." * 3}}),
                json.dumps({"cwd": str(root), "type": "assistant", "message": {"role": "assistant", "content": "Acknowledged, using uv." * 3}}),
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
                        "evidence_quote": "Acknowledged, using uv",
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
                        "description": "Since 2026-01-01, 2026-06-01 upgraded to v2",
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
                "project": str(root),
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


def test_asymmetric_excerpt_focus_and_limits():
    turns = [transcripts.Turn(0, "user", "early correction")]
    dump = "start\n" + chr(96) * 3 + "python\n" + "dump\n" * 100 + chr(96) * 3 + "\nverdict"
    turns.extend(transcripts.Turn(i, "assistant", dump) for i in range(1, 80))
    excerpt, included, meta = transcripts.format_turns_excerpt_with_meta(turns, max_chars=900)
    assert "early correction" in excerpt and "[code block: 100 lines omitted]" in excerpt
    assert included[0].index == 0 and included[-1].index == 79
    assert meta["highest_contiguous_index"] == 0 and meta["omitted_assistant"] > 0
    assert len(excerpt) <= 900
    assert "[20:ASSISTANT]" in transcripts.format_turns_excerpt(turns, focus_turn=20, max_chars=300)
    assert "ASSISTANT" not in transcripts.format_turns_excerpt(turns, user_only=True)
    single = [transcripts.Turn(9, "user", "x" * 10000 + "tail")]
    for n in (0, 1, 45, 100, 500, 1500):
        text = transcripts.format_turns_excerpt(single, max_chars=n)
        assert len(text) <= n
        if n >= 100:
            assert text.endswith("tail") and "truncated" in text


def test_contiguous_extraction_and_grounding(isolated_env):
    home, root = isolated_env
    folder = core.expected_memory_dir(root).parent
    folder.mkdir(parents=True)
    rows = [{"type": "user", "content": "Keep   version 42 at /Users/alice/repo " + "x" * 1300},
            {"type": "assistant", "content": "assistant alone says so"}]
    rows.extend({"type": "user", "content": f"turn {n} " + "y" * 2000} for n in range(2, 35))
    (folder / "many.jsonl").write_text("".join(json.dumps(dict(r, cwd=str(root))) + "\n" for r in rows))
    base = {"file": "note.md", "name": "note", "description": "See /Users/<user>/repo",
            "type": "project", "content": "Use /Users/<user>/repo with version 999 and --unknown",
            "evidence_quote": "keep version 42 at /Users/<user>/repo"}
    fake = FakeLLMRunner([{"candidates": [base, dict(base, evidence_quote="imagined"),
                           dict(base, type="feedback", evidence_quote="assistant alone")]},
                          {"candidates": [dict(base, description="[REDACTED_EMAIL]", evidence_quote="turn")]}])
    first = extract.run_extract(root, runner=fake, auto_apply="low-risk")
    assert first["queued"] == 1 and first["applied"] == 0
    data = json.loads((Path(first["proposal_dir"]) / "proposal.json").read_text())
    candidate, = data["queued_for_review"]
    assert candidate["source"] == "session:claude/many#turn=0"
    assert candidate["risk"] == "review"
    assert set(candidate["ungrounded_literals"]) == {"999", "--unknown"}
    assert str(home) in candidate["description"] and str(home) in candidate["content"]
    next_turn = extract.load_extract_state(root)["sessions"]["claude:many"]["last_turn_index"]
    assert 2 < next_turn < len(rows)
    for i in range(next_turn):
        assert f"[{i}:" in fake.calls[0][1]
    second = extract.run_extract(root, runner=fake)
    assert second["candidates_total"] == 0 and f"[{next_turn}:USER]" in fake.calls[1][1]


def test_single_digit_literals_ignore_markdown_numbering():
    assert security.missing_literals("Retry 3 times", "Retry 9 times") == ["3"]
    assert security.missing_literals("1. item\n  2. other", "item\nother") == []
    assert security.missing_literals("Retry 3 times", "3. Retry 9 times") == ["3"]


def test_dream_live_patch_packet_lock_and_literal_gate(isolated_env):
    _, root = isolated_env
    body = "old phrase\nrepeat repeat\n" + "x" * 8000 + "\nKEEP TAIL"
    assert core.cmd_save(root, "topic.md", "topic", "Limit 128", "project", "Topic", body) == 0
    assert core.cmd_save(root, "external.md", "external", "Other", "project", "Other", "Elsewhere") == 0
    update = {"action": "update_topic", "file": "topic.md"}
    fake = FakeLLMRunner([{"actions": [
        dict(update, rationale="From /Users/<user>/repo", edits=[{"find": "old phrase", "replace": "new phrase"},
                            {"find": "new phrase", "replace": "final phrase"}]),
        dict(update, edits=[{"find": "repeat", "replace": "bad"}]),
        dict(update, edits=[{"find": "missing", "replace": "bad"}]),
        dict(update, edits=[{"find": "old phrase", "replace": "[REDACTED_EMAIL]"}]),
        dict(update, content="summary", content_truncated=False),
        dict(update, file="external.md", content="other"),
        {"action": "sync_description", "file": "topic.md", "description": "Limit"},
    ]}])
    result = dream_engine.run_semantic_dream(root, runner=fake, max_candidates=1)
    evidence, = json.loads(fake.calls[0][1])["candidates"]
    assert evidence["content_truncated"] and evidence["content_chars"] >= 8000
    assert len(evidence["content_preview"]) == 6000 and "description:" not in evidence["content_preview"]
    proposal = Path(result["proposal_path"])
    data = json.loads(proposal.read_text())
    assert {a["reason"] for a in data["skipped"]} == {
        "patch_find_not_unique", "patch_find_missing", "content_truncated",
        "outside_evidence_packet", "invalid_or_redacted_fields",
    }
    assert len(data["actions"]) == 2 and data["actions"][1]["risk"] == "review"
    assert not dream_engine.apply_proposal(root, proposal, policy="low-risk")["applied"]
    applied = dream_engine.apply_proposal(root, proposal, policy="all")
    assert len(applied["applied"]) == 2
    text = (core.expected_memory_dir(root) / "topic.md").read_text()
    assert "final phrase" in text and "x" * 8000 + "\nKEEP TAIL" in text


def test_excerpt_watermark_skips_ineligible_and_defers_partial_boundary():
    T = transcripts.Turn
    turns = [T(4, "user", "x" * 180), T(5, "tool", "hidden"), T(6, "assistant", "\u200b")]
    _, selected, meta = transcripts.format_turns_excerpt_with_meta(turns, focus_turn=4)
    assert [t.index for t in selected] == [4] and meta["highest_contiguous_index"] == 6
    turns.extend([T(7, "user", "y" * 180), T(10, "user", "z" * 180)])
    _, selected, meta = transcripts.format_turns_excerpt_with_meta(turns, focus_turn=4, max_chars=360)
    assert [t.index for t in selected] == [4]
    assert meta["highest_contiguous_index"] == 6 and meta["omitted_user"] == 2
    _, selected, meta = transcripts.format_turns_excerpt_with_meta(turns, focus_turn=4, max_chars=165)
    assert len(selected) == 1 and "truncated" in selected[0].text
    assert meta["highest_contiguous_index"] == 6


def test_extract_defers_clipped_final_turn(isolated_env):
    _, root = isolated_env
    folder = core.expected_memory_dir(root).parent
    folder.mkdir(parents=True)
    final = "a" * 500 + "keep this middle" + "b" * 500
    prompts = ["x" * 1000] * 11 + [final]
    (folder / "boundary.jsonl").write_text("".join(
        json.dumps(dict(type="user", cwd=str(root), content=p)) + "\n" for p in prompts
    ))
    fake = FakeLLMRunner([{"candidates": []}] * 2)
    assert extract.run_extract(root, runner=fake)["sessions_succeeded"] == 1
    assert extract.load_extract_state(root)["sessions"]["claude:boundary"]["last_turn_index"] == 11
    assert "[11:USER]" not in fake.calls[0][1]
    assert extract.run_extract(root, runner=fake)["sessions_succeeded"] == 1
    assert final in fake.calls[1][1]


def test_excerpt_defers_earliest_clipped_turn_across_roles():
    T = transcripts.Turn
    turns = [T(0, "user", "x" * 150), T(1, "user", "y" * 2000), T(2, "assistant", "z" * 100)]
    _, _, meta = transcripts.format_turns_excerpt_with_meta(turns, focus_turn=0, max_chars=600)
    assert meta["highest_contiguous_index"] == 0


def test_extract_sparse_indices_and_ineligible_tail(isolated_env, monkeypatch):
    _, root = isolated_env
    T = transcripts.Turn
    turns = [T(2 * i, "user", str(i) + "z" * 1000) for i in range(20)]
    turns.extend([T(39, "tool", "result"), T(40, "assistant", "\u200b")])
    ref = transcripts.SessionRef("codex", "sparse", "", 0)
    monkeypatch.setattr(transcripts, "list_recent_sessions", lambda *a, **kw: [ref])

    def read(ref, *, after_index, budget):
        assert budget.remaining == 32 * 1024 * 1024
        return [t for t in turns if t.index >= after_index]

    monkeypatch.setattr(transcripts, "read_session_turns", read)
    fake = FakeLLMRunner([{"candidates": []}] * 2)
    for _ in range(2):
        assert extract.run_extract(root, runner=fake)["ok"]
    for t in turns[:-2]:
        assert sum(f"[{t.index}:USER]" in prompt for _, prompt in fake.calls) == 1
    state = extract.load_extract_state(root)["sessions"]["codex:sparse"]
    assert state["last_turn_index"] == 41 and state["turn_schema"] == 2


def test_active_short_session_and_idle_cutoff(isolated_env):
    import os
    import time

    _, root = isolated_env
    folder = core.expected_memory_dir(root).parent
    folder.mkdir(parents=True)
    line = json.dumps({"cwd": str(root), "type": "user", "content": "always use uv"}) + "\n"
    active = folder / "active.jsonl"
    idle = folder / "idle.jsonl"
    active.write_text(line)
    idle.write_text(line)
    os.utime(idle, (time.time() - 25 * 3600,) * 2)
    runner = FakeLLMRunner([{"candidates": []}])
    extract.run_extract(root, runner=runner)
    state = extract.load_extract_state(root)["sessions"]
    assert state["claude:active"]["last_turn_index"] == 0
    assert state["claude:idle"]["last_turn_index"] == 1
    active.write_text(line + line.replace("always use uv", "additional context " * 10))
    assert extract.run_extract(root, runner=runner)["sessions_succeeded"] == 1
    assert "always use uv" in runner.calls[0][1]


@pytest.mark.parametrize("tail", ["lines", "bytes"])
def test_codex_legacy_cursor_migration_and_partial_read(isolated_env, tail):
    home, root = isolated_env
    folder = home / ".codex/sessions"
    folder.mkdir(parents=True)
    prompt = "do not skip this preference " * 10
    rows = [
        {"type": "session_meta", "payload": {"cwd": str(root), "id": "old"}},
        {"type": "event_msg", "payload": {"type": "user_message", "message": prompt}},
        {"type": "response_item", "payload": {"role": "user", "content": prompt}},
    ]
    padding = "{}\n" * 20000 if tail == "lines" else "x" * (8 * 1024 * 1024)
    (folder / "test.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows) + padding)
    extract.save_extract_state(root, {"sessions": {"codex:old": {"last_turn_index": 2}}})
    fake = FakeLLMRunner([{"candidates": []}])
    first = extract.run_extract(root, runner=fake)
    assert first["partial"]
    assert first["partial_sessions"] == ["codex:old"] and first["sessions_succeeded"] == 1
    state = extract.load_extract_state(root)["sessions"]["codex:old"]
    assert state["turn_schema"] == 2 and state["last_turn_index"] == 1
    assert extract.run_extract(root, runner=fake)["sessions_scanned"] == 0


@pytest.mark.parametrize("marker", ["[… 200 chars truncated …]", "[code block: 20 lines omitted]"])
def test_grounding_rejects_discontinuous_wrong_or_short_quotes(marker):
    turns = [transcripts.Turn(0, "user", f"first half\n{marker}\nsecond half"),
             transcripts.Turn(1, "user", "other evidence")]
    base = dict(file="topic.md", name="topic", type="project", description="test", content="body")
    fake = FakeLLMRunner([{"candidates": [
        dict(base, evidence_quote="first half second half"),
        dict(base, evidence_quote="second half", evidence_turn=1),
        dict(base, evidence_quote="rst half"),
    ]}])
    assert extract._extract_from_excerpt(fake, transcripts.SessionRef("omp", "sample", "", 0),
                                         "", "", turns) == []


def test_extract_unsupported_description_and_alias_type(isolated_env):
    _, root = isolated_env
    folder = core.expected_memory_dir(root).parent
    folder.mkdir(parents=True)
    (folder / "topic.jsonl").write_text(json.dumps({
        "cwd": str(root), "type": "user", "content": "Release date 2026-01-01, batch 06. " * 6,
    }))
    fake = FakeLLMRunner([{"candidates": [dict(file="topic.md", name="topic", type="project",
        aliases="bad", description="Release date 2026-06-01 --bogus", content="Release date",
        evidence_quote="Release date", evidence_turn=0)]}])
    result = extract.run_extract(root, runner=fake, auto_apply="low-risk")
    candidate, = json.loads((Path(result["proposal_dir"]) / "proposal.json").read_text())["queued_for_review"]
    assert candidate["aliases"] == [] and candidate["risk"] == "review"
    assert candidate["ungrounded_literals"] == ["2026-06-01", "--bogus"]


def test_dream_checks_project_and_new_literals_twice(isolated_env):
    _, root = isolated_env
    assert core.cmd_save(root, "topic.md", "topic", "Limit 128", "project", "Topic", "Use --safe") == 0
    fake = FakeLLMRunner([{"actions": [
        dict(action="sync_description", file="topic.md", description="Limit 128 --invented"),
        dict(action="sync_description", file="topic.md", description="Limit 128 --safe"),
    ]}])
    proposal = Path(dream_engine.run_semantic_dream(root, runner=fake)["proposal_path"])
    data = json.loads(proposal.read_text())
    assert [a["risk"] for a in data["actions"]] == ["review", "low"]
    proposal.write_text(json.dumps(dict(data, project=str(root.parent))))
    result = dream_engine.apply_proposal(root, proposal, policy="all")
    assert not result["ok"] and "project mismatch" in result["error"]
    assert not (core.cache_dir(root) / "snapshots").exists()
    data["actions"][0]["risk"] = "low"
    proposal.write_text(json.dumps(data))
    result = dream_engine.apply_proposal(root, proposal)
    assert result["ok"] and len(result["applied"]) == 1 and result["skipped"][0]["reason"] == "held_for_review"
    assert "--safe" in (core.expected_memory_dir(root) / "MEMORY.md").read_text()


def test_dream_rollback_global_reactivation_and_auto_cold(isolated_env, monkeypatch):
    _, root = isolated_env
    assert core.cmd_save(root, "topic.md", "topic", "Notes", "project", "Topic", "New") == 0
    assert core.cmd_save(root, "old.md", "old", "Older", "project", "Old", "Archived") == 0
    mdir = core.expected_memory_dir(root)
    dream_engine._archive_pointer_line(mdir, "old.md")
    gdir = core.global_memory_dir()
    gdir.mkdir(parents=True)
    (gdir / "topic.md.off").write_text("Previous global body\n")
    (gdir / "MEMORY-archive.md").write_text("# Archive\n\n- Topic (cold: `topic.md.off`)\n")
    fake = FakeLLMRunner([{"actions": [
        dict(action="add_aliases", file="topic.md", aliases=["alias"]),
        dict(action="promote_to_global", file="topic.md"),
    ]}])
    proposal = Path(dream_engine.run_semantic_dream(root, runner=fake)["proposal_path"])
    monkeypatch.setattr(core, "MAX_MEMORY_FILES", 2)

    def state():
        return {p: p.read_bytes() for folder in (mdir, gdir) for p in folder.iterdir()
                if p.is_file() and ".bak.pre-" not in p.name}

    before = state()
    original_save = core.cmd_save

    def fail_after_promotion(*args, **kwargs):
        rc = original_save(*args, **kwargs)
        if kwargs.get("scope") == "global" and rc == 0:
            assert (mdir / "old.md.off").is_file()
            assert not (gdir / "topic.md.off").exists()
            assert "topic.md.off" not in (gdir / "MEMORY-archive.md").read_text()
            return 7
        return rc

    monkeypatch.setattr(core, "cmd_save", fail_after_promotion)
    result = dream_engine.apply_proposal(root, proposal, policy="all", allow_global=True)
    assert "cmd_save returned 7" in result["error"] and result["rollback"]["ok"]
    assert state() == before


def test_dream_rollback_first_global_save_and_backup_names(isolated_env, monkeypatch):
    _, root = isolated_env
    name = "notes.bak.md"
    assert core.cmd_save(root, name, "notes", "Notes", "project", "Notes", "Initial") == 0
    folder = core.expected_memory_dir(root)
    original = (folder / name).read_bytes()
    (folder / "notes.md.bak.pre-test").write_text("skip")
    fake = FakeLLMRunner([{"actions": [
        dict(action="add_aliases", file=name, aliases=["alias"]),
        dict(action="promote_to_global", file=name),
    ]}])
    proposal = Path(dream_engine.run_semantic_dream(root, runner=fake)["proposal_path"])
    gdir = core.global_memory_dir()
    assert not gdir.exists()
    original_save = core.cmd_save

    def failing_save(*args, **kwargs):
        assert original_save(*args, **kwargs) == 0
        if kwargs.get("scope") == "global":
            assert (gdir / name).exists()
            (gdir / "unrelated.md").write_text("keep")
            return 7
        return 0

    monkeypatch.setattr(core, "cmd_save", failing_save)
    result = dream_engine.apply_proposal(root, proposal, policy="all", allow_global=True)
    assert not result["ok"] and "cmd_save returned 7" in result["error"] and result["rollback"]["ok"]
    snapshot = core.cache_dir(root) / "snapshots" / result["snapshot_id"]
    assert (snapshot / "memory" / name).read_bytes() == original == (folder / name).read_bytes()
    assert not (snapshot / "memory/notes.md.bak.pre-test").exists()
    assert not (gdir / name).exists() and not (gdir / "MEMORY.md").exists()
    assert (gdir / "unrelated.md").read_text() == "keep"
    monkeypatch.setattr(dream_engine, "rollback_snapshot", lambda *a, **kw: {"ok": False, "error": "failed check"})
    failed = dream_engine.apply_proposal(root, proposal, policy="all", allow_global=True)
    assert not failed["ok"] and "rollback failed: failed check" in failed["error"]
