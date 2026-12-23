"""Project-scoped retrieval with synthetic local transcripts."""

import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

from agent_memory import core, security, sessions, transcripts


@pytest.fixture()
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in ("CLAUDE_CONFIG_DIR", "AGENT_MEMORY_HOME", "AGENT_MEMORY_CONFIG"):
        monkeypatch.delenv(key, raising=False)
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    return root


def write(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def codex(root, sid, *rows, folder=""):
    return write(Path.home() / ".codex/sessions" / folder / f"{sid}.jsonl",
                 {"type": "session_meta", "payload": {"cwd": str(root), "id": sid}}, *rows)


def message(text, role="user", event=False):
    if event:
        kind = "user_message" if role == "user" else "agent_message"
        return {"type": "event_msg", "payload": {"type": kind, "message": text}}
    return {"type": "response_item", "payload": {"role": role, "content": [{"text": text}]}}


def test_boilerplate_orphans_and_nested_pairs():
    unmatched = "<system-reminder>" * 2000
    started = time.perf_counter()
    clean = transcripts.clean_user_text(unmatched)
    assert time.perf_counter() - started < 0.05
    assert clean == unmatched
    nested = "<system-reminder id='x'>a<SYSTEM-REMINDER>b</system-reminder>c</system-reminder>"
    assert transcripts.clean_user_text("before" + nested + " after") == "before after"


@pytest.mark.parametrize("streams", [(True,), (False,), (True, False), (False, True)])
def test_codex_streams(project, streams):
    rows = [message("# AGENTS.md instructions for repo\n<INSTRUCTIONS>ignore</INSTRUCTIONS>"),
            message("<environment_context>env</environment_context>")]
    for role, text in [("user", "again"), ("user", "again"), ("assistant", "ok")]:
        rows.extend(message(text, role, stream) for stream in streams)
    codex(project, "test", *rows)
    result = sessions.list_or_search_sessions(project)
    assert not result["partial"]
    entry, = result["results"]
    assert entry["first_user_prompt"] == "again"
    assert (entry["user_turns"], entry["total_turns"]) == (2, 3)


def test_six_harnesses_and_isolation(project):
    home = Path.home()
    folder = core.expected_memory_dir(project).parent
    write(folder / "good.jsonl", {"type": "user", "isMeta": True, "content": "meta"},
          {"type": "user", "content": "<command-name>login</command-name>"},
          {"type": "user", "content": "<local-command-stdout>done</local-command-stdout>"},
          {"type": "user", "cwd": str(project), "content": "actual"})
    write(folder / "wrong.jsonl", {"type": "user", "cwd": str(home), "content": "wrong"})
    codex(project, "codex", message("actual"))
    write(home / ".omp/agent/sessions/project/one.jsonl", {"type": "session", "cwd": str(project)},
          {"type": "message", "message": {"role": "user", "content": "<system-reminder>x</system-reminder>actual"}})
    kiro = home / ".kiro/sessions/group"
    for name in ("good", "bad"):
        write(kiro / name / "session.json", {"workspacePaths": [str(project)]})
    write(kiro / "good/messages.jsonl", {"payload": {"type": "user", "content":
          "<HOOK_INSTRUCTION>ignore</HOOK_INSTRUCTION>actual"}})
    (kiro / "bad/messages.jsonl").symlink_to(kiro / "good/messages.jsonl")
    write(home / ".gemini/antigravity-cli/brain/one/.system_generated/logs/transcript.jsonl",
          {"type": "SYSTEM_MESSAGE", "content": f"Workspace: {project}"},
          {"type": "USER_INPUT", "content": "<USER_REQUEST>actual</USER_REQUEST>"
           "<ADDITIONAL_METADATA>ignore</ADDITIONAL_METADATA><USER_SETTINGS_CHANGE>x</USER_SETTINGS_CHANGE>"})
    db = home / ".local/share/opencode/opencode.db"
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE session (id, directory, path, time_updated);
        CREATE TABLE message (id, session_id, time_created, data);
        CREATE TABLE part (message_id, session_id, time_created, data);
    """)
    now = time.time() * 1000
    conn.executemany("INSERT INTO session VALUES (?, ?, NULL, ?)",
                     [(str(i), str(home), now + i) for i in range(100)] + [("one", str(project), now)])
    conn.execute("INSERT INTO message VALUES (1, 'one', 0, ?)", (json.dumps({"role": "user"}),))
    conn.execute("INSERT INTO part VALUES (1, 'one', 0, ?)", (json.dumps({"type": "text", "text": "actual"}),))
    conn.commit()
    results = sessions.list_or_search_sessions(project)["results"]
    assert len(results) == 6
    assert {e["harness"] for e in results} == set(transcripts.ALL_TRANSCRIPT_HARNESSES)
    assert all(e["first_user_prompt"] == "actual" for e in results)
    assert str(home) not in json.dumps(results)
    ref, = transcripts.list_recent_sessions(project, harnesses=["opencode"])
    conn.execute("UPDATE session SET directory = ?", (str(home),))
    conn.commit()
    conn.close()
    assert not transcripts.read_session_turns(ref)


def test_id_resolution_and_bounds(project):
    codex(project, "abcdefgh-one", message("yes"))
    codex(project, "abcdefgh-two", message("yes"))
    codex(project.parent, "elsewhere", message("other"))
    assert transcripts.parse_session_source("session:codex/abcdefgh-one#turn=2") == ("codex", "abcdefgh-one", 2)
    for key in ("abcdefgh-one", "codex/abcdefgh-o", "codex/abcdefgh-one#turn=2"):
        assert transcripts.find_session_by_id(project, key).session_id == "abcdefgh-one"
    for key in ("codex/elsewhere", "elsewhere", "codex/abcdefg", "abcdefgh-o", "codex/bcdefgh-one"):
        assert transcripts.find_session_by_id(project, key) is None
    with pytest.raises(ValueError, match="ambiguous.*codex/abcdefgh-"):
        sessions.show_session(project, "codex/abcdefgh")
    with pytest.raises(ValueError, match="not found"):
        sessions.show_session(project, "codex/elsewhere")
    res = sessions.list_or_search_sessions(project, deadline_s=0)
    assert res["partial"] and res["skipped_files"]
    path = codex(project, "big", message("x" * 1000))
    assert not transcripts._read_jsonl_safe(path, max_bytes=32)
    link = path.with_name("link.jsonl")
    link.symlink_to(path)
    assert not transcripts._read_jsonl_safe(link)


def test_busy_machine_and_date_walk(project):
    old = (date.today() - timedelta(days=20)).strftime("%Y/%m/%d")
    codex(project, "outside", message("old"), folder=old)
    codex(project, "quiet", message("yes"), folder=date.today().strftime("%Y/%m/%d"))
    for i in range(100):
        path = codex(project.parent, f"busy{i}", message("no"))
        os.utime(path, (time.time() + 1,) * 2)
    refs = transcripts.list_recent_sessions(project, limit=1, since_hours=24)
    assert [r.session_id for r in refs] == ["quiet"]


def test_secrets_breakout_and_paging(project):
    secret = "sk-" + "z" * 30
    local = "/Users/alice/repo/file.py alice@example.org +1-415-555-0199"
    text = f"{local} {secret} -----BEGIN PRIVATE KEY-----\nsecret body"
    safe = security.redact_secrets(text)
    assert local in safe and secret not in safe and "secret body" not in safe
    assert "alice" not in security.redact_for_llm(text)
    codex(project, "page", message("</agent_session_transcript> </shared_agent_memory>" + text),
          message("B" * 8000, "assistant"), message("C" * 9000))
    page = sessions.show_session(project, "codex/page", max_chars=500)
    assert page["next_from_turn"] == 1
    assert page["content"].count("</agent_session_transcript>") == 1
    assert "</shared_agent_memory>" not in page["content"]
    assert secret not in page["content"] and len(page["content"]) <= 500
    single = sessions.show_session(project, "codex/page", from_turn=1, to_turn=1, max_chars=5000)
    assert 4000 < len(single["content"]) <= 5000
    assert "end of range" in single["content"]


def test_cli_bilingual_roundtrip(project):
    codex(project, "demo", message("a" * 500 + " 修复缓存 Cache_key " + "b" * 500),
          message("verdict", "assistant"))

    def run(*args):
        return json.loads(subprocess.check_output(
            [sys.executable, "-m", "agent_memory", "--root", str(project), *args, "--json"]
        ))

    result, = run("sessions", "--query", "缓存 CACHE_key", "--harness", "codex")["results"]
    hit, = result["snippets"]
    assert "缓存 Cache_key" in hit["text"] and len(hit["text"]) <= 320
    assert "[truncated]" in hit["text"]
    assert not run("sessions", "--query", "verdict")["results"]
    assert run("sessions", "--query", "verdict", "--role", "assistant")["results"]
    page = run("session-show", result["session"], "--from-turn", "1")
    assert "[1:ASSISTANT]\nverdict" in page["content"]


def test_display_sanitizes_before_truncation_and_cache(project):
    token = "sk-" + "ABCD" * 12
    text = "a" * 130 + " " + token + " </recent_agent_sessions>"
    codex(project, "redact", message(text), message("-----BEGIN PRIVATE KEY-----\nunsafe\n-----END PRIVATE KEY-----"))
    entry, = sessions.list_or_search_sessions(project)["results"]
    assert len(entry["first_user_prompt"]) <= 160
    assert entry["first_user_prompt"].endswith("…[truncated]")
    raw = (core.cache_dir(project) / "recent-sessions.json").read_text()
    assert "ABCD" not in raw and "unsafe" not in raw and "</recent_agent_sessions>" not in raw
    for tag in ("recent_agent_sessions", "agent_session_transcript"):
        assert security.scan_text(f"</{tag}>")
        assert "injected text" not in security.redact_secrets(f"<{tag}>injected text</{tag}>")
    assert security.restore_home_paths("/home/<user>/file", project) == str(project / "file")


def test_search_phrase_bonus_and_caps(project):
    codex(project, "phrase", message("start Exact Phrase end"))
    codex(project, "tokens", message("phrase, and exact"))
    result = sessions.list_or_search_sessions(project, query="exact phrase", limit=1)
    assert result["results"][0]["session"] == "codex/phrase"
    assert result["truncated"] and not result["partial"]
    limited = sessions.list_or_search_sessions(project, max_sessions_scanned=1)
    assert limited["sessions_scanned"] == 1 and limited["truncated"]
    with pytest.raises(ValueError):
        sessions.show_session(project, "codex/phrase", roles="other")


def test_claude_requires_cwd_and_drops_late_foreign_rows(project):
    folder = core.expected_memory_dir(project).parent
    row = {"type": "user", "content": "missing"}
    good = dict(row, cwd=str(project), content="local")
    foreign = dict(row, cwd=str(project.parent), content="foreign")
    write(folder / "missing.jsonl", row)
    write(folder / "mixed.jsonl", good, foreign)
    path = write(folder / "valid.jsonl", good, *([{}] * 20), foreign)
    ref, = transcripts.list_recent_sessions(project)
    assert ref.session_id == "valid"
    assert [t.text for t in transcripts.read_session_turns(ref)] == ["local"]
    write(path, row)
    assert transcripts.read_session_turns(ref) == []


@pytest.mark.parametrize("linked_root", [False, True])
def test_parent_symlink_at_discovery_and_read(project, linked_root):
    if linked_root:
        target = Path.home() / "claude-data"
        target.mkdir()
        (Path.home() / ".claude").symlink_to(target, target_is_directory=True)
    folder = core.expected_memory_dir(project).parent
    write(folder / "session.jsonl", {"type": "user", "cwd": str(project), "content": "local"})
    ref, = transcripts.list_recent_sessions(project)
    assert [t.text for t in transcripts.read_session_turns(ref)] == ["local"]
    for target in (project.parent / "outside", folder.parent / "sibling"):
        folder.rename(target)
        folder.symlink_to(target, target_is_directory=True)
        assert not transcripts.list_recent_sessions(project)
        assert not transcripts.read_session_turns(ref)
        folder.unlink()
        target.rename(folder)


def test_agy_conflicting_workspace(project):
    path = Path.home() / ".gemini/antigravity-cli/brain/sample/.system_generated/logs/transcript.jsonl"
    command = f"Command Working Directory: {project}"
    write(path, {"type": "SYSTEM_MESSAGE", "content": f"Workspace: {project.parent}\n{command}"})
    assert not transcripts.list_recent_sessions(project)
    for field in ("cwd", "workspace", "workspace_root", "project"):
        write(path, {"type": "SYSTEM_MESSAGE", "content": command}, {field: str(project.parent)})
        assert not transcripts.list_recent_sessions(project)
    write(path, {"type": "SYSTEM_MESSAGE", "content": command})
    assert transcripts.list_recent_sessions(project)


@pytest.mark.parametrize("harness", ["codex", "omp", "kiro", "agy"])
def test_file_metadata_rechecked_on_read(project, harness):
    home = Path.home()

    def store(root):
        if harness == "codex":
            write(home / ".codex/sessions/sample.jsonl", {"type": "session_meta", "payload": {
                "cwd": str(root), "runtime_workspace_roots": [str(project)]}}, message("actual"))
        elif harness == "omp":
            write(home / ".omp/agent/sessions/sample.jsonl", {"type": "session", "cwd": str(root)},
                  {"type": "message", "message": {"role": "user", "content": "actual"}})
        elif harness == "kiro":
            folder = home / ".kiro/sessions/group/sample"
            write(folder / "session.json", {"workspacePaths": [str(root)]})
            write(folder / "messages.jsonl", {"payload": {"type": "user", "content": "actual"}})
        else:
            content = (f'<shared_agent_memory project="{root}">\n# MEMORY.md\nWorkspace: {project}\n'
                       f'<shared_agent_memory project="{project}">nested</shared_agent_memory>\n'
                       '</shared_agent_memory>')
            write(home / ".gemini/antigravity-cli/brain/sample/.system_generated/logs/transcript.jsonl",
                  {"type": "SYSTEM_MESSAGE", "content": content}, {"type": "USER_INPUT", "content": "actual"})

    store(project)
    ref, = transcripts.list_recent_sessions(project)
    assert transcripts.read_session_turns(ref)[0].text == "actual"
    store(home)
    assert transcripts.read_session_turns(ref) == []
    assert transcripts.list_recent_sessions(project) == []


def test_opencode_conflicting_paths_and_bad_timestamp(project):
    db = Path.home() / ".local/share/opencode/opencode.db"
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE session (id, directory, path, time_updated);
        CREATE TABLE message (id, session_id, time_created, data);
        CREATE TABLE part (message_id, session_id, time_created, data);
        INSERT INTO message VALUES (1, 'fallback', 0, '{"role":"user"}');
        INSERT INTO part VALUES (1, 'fallback', 0, '{"type":"text","text":"local"}');
    """)
    here, there = str(project), str(project.parent)
    conn.executemany("INSERT INTO session VALUES (?, ?, ?, 'invalid')",
                     [("wrong", there, here), ("mixed", here, there), ("fallback", "", here)])
    conn.commit()
    ref, = transcripts.list_recent_sessions(project)
    assert ref.mtime == 0 and transcripts.read_session_turns(ref)[0].text == "local"
    conn.execute("UPDATE session SET directory = ?", (there,))
    conn.commit()
    conn.close()
    assert not transcripts.read_session_turns(ref)


def test_opencode_row_limit_keeps_cache_writable(project):
    db = Path.home() / ".local/share/opencode/opencode.db"
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE session (id, directory, time_updated);
        CREATE TABLE message (id, session_id, time_created, data);
        CREATE TABLE part (message_id, session_id, time_created, data);
        INSERT INTO message VALUES (1, 'long', 0, '{"role":"user"}');
        INSERT INTO part VALUES (1, 'long', 0, '{"type":"text","text":"visible"}');
    """)
    conn.execute("INSERT INTO session VALUES ('long', ?, ?)", (str(project), time.time() * 1000))
    conn.executemany("INSERT INTO part VALUES (1, 'long', ?, '{}')", ((i,) for i in range(1, 5001)))
    conn.commit()
    conn.close()
    result = sessions.list_or_search_sessions(project)
    assert result["truncated_files"] == 1 and result["partial"] and not result["scan_failed"]
    cache = json.loads((core.cache_dir(project) / "recent-sessions.json").read_text())
    assert cache["partial"] and cache["entries"][0]["first_user_prompt"] == "visible"


def test_busy_cache_refresh_and_incomplete_lookup(project):
    now = time.time()
    for i in range(2100):
        path = codex(project, f"z{i}", message("old"))
        os.utime(path, (now - 10 * 86400,) * 2)
    codex(project, "a", message("new"))
    cache = core.cache_dir(project) / "recent-sessions.json"
    result = sessions.list_or_search_sessions(project)
    assert not result["partial"] and result["results"][0]["session_id"] == "a"
    assert json.loads(cache.read_text())["partial"] is False
    for i in range(205):
        codex(project, f"b{i}", message("busy"))
    path = codex(project, "latest", message("fresh"))
    os.utime(path, (now + 5,) * 2)
    block, _ = sessions.get_recent_sessions_block(project, ttl_s=-1, refresh_deadline_s=2)
    assert "fresh" in block
    data = json.loads(cache.read_text())
    assert data["partial"] and data["entries"][0]["session_id"] == "latest"
    assert transcripts.find_session_by_id(project, "codex/latest")
    assert sessions.show_session(project, "codex/latest")["partial"]
    with pytest.raises(ValueError, match="incomplete scan, retry with narrower scope or exact harness"):
        transcripts.find_session_by_id(project, "codex/missing")


def test_large_transcript_refreshes_partial_cache(project):
    path = codex(project, "big", message("visible prompt"))
    with path.open("ab") as fh:
        fh.write(b'{"padding":"' + b"x" * (8 * 1024 * 1024) + b'"}\n')
    result = sessions.list_or_search_sessions(project)
    assert result["partial"] and not result["scan_failed"]
    assert sessions.show_session(project, "codex/big")["partial"]
    cache = core.cache_dir(project) / "recent-sessions.json"
    assert json.loads(cache.read_text())["partial"]
    codex(project, "new", message("fresh prompt"))
    block, _ = sessions.get_recent_sessions_block(project, ttl_s=-1, refresh_deadline_s=2)
    assert "visible prompt" in block and "fresh prompt" in block
    saved = cache.read_bytes()
    assert json.loads(saved)["partial"]
    assert sessions.list_or_search_sessions(project, deadline_s=0)["scan_failed"]
    assert cache.read_bytes() == saved


def test_read_errors_and_deadlines_fail_scan(project):
    path = codex(project, "test", message("hello"))
    for source, budget in [(path, transcripts.ReadBudget(deadline=0)),
                           (path.with_name("missing.jsonl"), transcripts.ReadBudget())]:
        assert not transcripts._read_jsonl_safe(source, budget=budget)
        assert budget.scan_failed and budget.partial and not budget.file_truncated


def test_codex_repeat_after_reply(project):
    codex(project, "again", message("again", event=True), message("ok", "assistant"), message("again"))
    ref, = transcripts.list_recent_sessions(project)
    assert [t.text for t in transcripts.read_session_turns(ref)] == ["again", "ok", "again"]


def test_tiny_clip_unicode_offsets_and_range(project):
    for n in (-1, 0, 5, 12, 17):
        for pos in (0, 500):
            assert len(sessions._clip("a" * 1000, n, pos)) <= max(n, 0)
    codex(project, "unicode", message("ßİ" * 400 + " TARGET " + "b" * 1000), message("last"))
    for q in ("target", "target second"):
        entry, = sessions.list_or_search_sessions(project, query=q)["results"]
        assert "TARGET" in entry["snippets"][0]["text"]
    assert "end of range" in sessions.show_session(project, "codex/unicode", to_turn=0)["content"]
    assert "end of session" in sessions.show_session(project, "codex/unicode", to_turn=1)["content"]


def test_exact_lookup_budget_and_incomplete_scan(project, monkeypatch):
    started = time.monotonic()

    def discover(root, *, budget, stats, **kwargs):
        assert started + 2.0 <= budget.deadline <= time.monotonic() + 2.0
        assert budget.remaining == 32 * 1024 * 1024
        stats["partial"] = True
        return [transcripts.SessionRef("codex", "abcdefgh-123", "", 0)]

    monkeypatch.setattr(transcripts, "list_recent_sessions", discover)
    assert transcripts.find_session_by_id(project, "codex/abcdefgh-123")
    for missing in ("codex/abcdefgh", "absent"):
        with pytest.raises(ValueError, match="incomplete scan, retry with narrower scope or exact harness"):
            transcripts.find_session_by_id(project, missing)
