"""Cross-harness shared agent memory.

Shares Claude Code's canonical per-project auto-memory store across Claude Code,
Codex, OpenCode, omp, kiro-cli, and agy via SessionStart hooks, a stdio MCP
server, and atomic locked read/write helpers.
"""

__version__ = "0.1.0"
