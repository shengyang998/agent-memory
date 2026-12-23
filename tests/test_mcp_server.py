"""Tests for the zero-dependency stdio JSON-RPC 2.0 MCP server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent_memory import core, mcp_server


@pytest.fixture()
def isolated_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("AGENT_MEMORY_HOME", raising=False)

    repo = tmp_path / "mcp-repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    return home, repo


def test_mcp_protocol_and_all_tools(isolated_repo: tuple[Path, Path]) -> None:
    _home, repo = isolated_repo
    root_str = str(repo)

    # Initialize
    init = mcp_server.handle_request(
        core,
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
    )
    assert init is not None
    assert init["result"]["serverInfo"]["name"] == "agent-memory"

    # Notification returns None
    assert mcp_server.handle_request(core, {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    # List tools
    listed = mcp_server.handle_request(core, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert listed is not None
    names = {t["name"] for t in listed["result"]["tools"]}
    assert names == {
        "memory_path",
        "memory_digest",
        "memory_search",
        "memory_show",
        "memory_save",
        "memory_check",
        "memory_sessions",
        "memory_session_show",
    }

    # memory_path before saving
    res = mcp_server.dispatch_tool(core, "memory_path", {"root": root_str})
    assert not res.get("isError")
    path_info = json.loads(res["content"][0]["text"])
    assert path_info["index_exists"] is False

    # memory_save
    res = mcp_server.dispatch_tool(
        core,
        "memory_save",
        {
            "root": root_str,
            "file": "project_arch.md",
            "name": "project-arch",
            "description": "Uses canonical file store with flock",
            "type": "project",
            "title": "Architecture",
            "source": "file: src/agent_memory/core.py",
            "content": "Single source of truth under ~/.claude/projects/.",
        },
    )
    assert not res.get("isError")

    # memory_digest
    res = mcp_server.dispatch_tool(core, "memory_digest", {"root": root_str})
    assert not res.get("isError")
    assert "project_arch.md" in res["content"][0]["text"]

    # memory_show
    res = mcp_server.dispatch_tool(core, "memory_show", {"root": root_str, "file": "project_arch.md"})
    assert not res.get("isError")
    assert "Single source of truth" in res["content"][0]["text"]

    # memory_search
    res = mcp_server.dispatch_tool(core, "memory_search", {"root": root_str, "query": "single source"})
    assert not res.get("isError")
    assert "project_arch.md" in res["content"][0]["text"]

    # memory_check
    res = mcp_server.dispatch_tool(core, "memory_check", {"root": root_str})
    assert not res.get("isError")
    health = json.loads(res["content"][0]["text"])
    assert health["ok"] is True


def test_mcp_stdio_ndjson_and_content_length_subprocess(isolated_repo: tuple[Path, Path]) -> None:
    home, repo = isolated_repo
    env = dict(os.environ)
    env["HOME"] = str(home)
    env.pop("CLAUDE_CONFIG_DIR", None)
    env.pop("AGENT_MEMORY_HOME", None)

    # 1. NDJSON framing
    ndjson_input = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}) + "\n"
    ).encode("utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "agent_memory", "--root", str(repo), "mcp"],
        input=ndjson_input,
        capture_output=True,
        env=env,
        check=True,
    )
    lines = [line for line in proc.stdout.decode("utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert json.loads(lines[0])["id"] == 1
    assert json.loads(lines[1])["result"] == {}

    # 2. Content-Length (LSP) framing
    body = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
    lsp_input = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body

    proc2 = subprocess.run(
        [sys.executable, "-m", "agent_memory", "--root", str(repo), "mcp"],
        input=lsp_input,
        capture_output=True,
        env=env,
        check=True,
    )
    raw = proc2.stdout
    assert raw.startswith(b"Content-Length: ")
    header, payload = raw.split(b"\r\n\r\n", 1)
    length = int(header.decode("ascii").split(":", 1)[1].strip())
    assert len(payload) == length
    assert json.loads(payload.decode("utf-8"))["id"] == 7


def test_session_tools_root_lock_and_global_stdio(isolated_repo):
    home, repo = isolated_repo
    tools = {t["name"]: t for t in mcp_server.TOOLS}
    assert len(tools) == 8
    for name in ("memory_sessions", "memory_session_show"):
        assert tools[name]["annotations"] == mcp_server.READ_ONLY_ANNOTATIONS
        assert tools[name]["inputSchema"]["additionalProperties"] is False
    other = home / "other"
    other.mkdir()
    folder = core.expected_memory_dir(other).parent
    folder.mkdir(parents=True)
    (folder / "sample.jsonl").write_text(json.dumps({"type": "user", "cwd": str(other), "content": "second project"}))

    def call(*args):
        payloads = [
            ("memory_sessions", {"root": str(other)}),
            ("memory_session_show", {"root": str(other), "session": "claude/sample"}),
            ("memory_session_show", {"root": str(repo), "session": "claude/sample"}),
        ]
        data = "".join(json.dumps({"id": i, "jsonrpc": "2.0", "method": "tools/call",
                                   "params": {"name": name, "arguments": params}}) + "\n"
                       for i, (name, params) in enumerate(payloads))
        out = subprocess.check_output([sys.executable, "-m", "agent_memory", *args, "mcp"],
                                      text=True, input=data)
        return [json.loads(line)["result"] for line in out.splitlines()]

    locked = call("--root", str(repo))
    assert all(res.get("isError") for res in locked)
    assert "--root" in locked[0]["content"][0]["text"]
    glob = call()
    assert "second project" in glob[0]["content"][0]["text"]
    assert "second project" in glob[1]["content"][0]["text"]
    assert glob[2]["isError"]
