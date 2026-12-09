# agent-memory

Share one canonical per-project memory store across multiple AI coding harnesses — without copying files or letting parallel memory stores drift.

Supported harnesses:

| Harness | Auto-inject at session start | Global rules / steering | Read / write tools |
| --- | --- | --- | --- |
| **Claude Code** (`claude`) | Native (`MEMORY.md`) | `~/.claude/CLAUDE.md` (`@~/.agents/AGENTS.md`) | Native auto-memory |
| **OpenCode** (`opencode`) | `opencode-claude-memory` plugin | `~/.config/opencode/AGENTS.md` (managed block) | Native plugin tools |
| **Codex CLI** (`codex`) | `~/.codex/hooks.json` (`SessionStart`) | `~/.codex/AGENTS.md` (managed block) | `agent_memory` MCP server + CLI |
| **Oh My Pi** (`omp`) | `~/.omp/agent/extensions/agent-memory.ts` | `~/.agents/AGENTS.md` (managed block) | `agent-memory` MCP server + CLI |
| **Kiro CLI** (`kiro`) | `~/.kiro/hooks/agent-memory.json` (`SessionStart`) | `~/.kiro/steering/agent-memory.md` | `agent-memory` MCP server + CLI |
| **Antigravity** (`agy`) | `~/.gemini/config/hooks.json` (`SessionStart`) | `~/.gemini/config/AGENTS.md` (managed block) | `agent-memory` MCP server + CLI |

## How it works

1. **Single canonical store**: uses Claude Code's per-project auto-memory directory (`~/.claude/projects/<sanitized-git-root>/memory/`, with `MEMORY.md` plus one Markdown topic file per memory). Linked git worktrees automatically resolve back to the main checkout, matching Claude Code and `opencode-claude-memory`'s path sanitization (djb2 base36 suffix past 200 UTF-16 code units).
2. **Automatic session-start recall**: `agent-memory hook <harness>` runs fail-open on `SessionStart` and injects `MEMORY.md` verbatim when it fits within Claude Code's 200-line / 25,000 UTF-16-unit startup budget (falling back to a prioritized digest that preserves `user`/`feedback` rules first and newest `project` notes next).
3. **Atomic cross-harness writes**: `agent-memory mcp` exposes a zero-dependency stdio JSON-RPC 2.0 MCP server (supporting both NDJSON and `Content-Length` framing) backed by `flock` locking and atomic `os.replace` writes.
4. **Bounded index & cold storage**:
   - `compact --write` trims `MEMORY.md` to 20,000 UTF-16 units (below Claude Code's 25,000-unit hard cap), moving older project pointers to `MEMORY-archive.md`.
   - `cold --write` renames the oldest archived `project`/`reference` files to `<name>.md.off` to stay within the 200-file hot scan cap (`opencode-claude-memory`), while keeping them readable via `show` and searchable via `search`.
   - `sync` is strictly read-only with respect to catalogs: it validates links/budgets and refreshes cached `digest.md` and `health.json` under `~/.agents/projects/<key>/`. Repairs require an explicit `reconcile` while native writers are idle.

## Requirements

- macOS or Linux
- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (recommended) or `pip`

## Install

```bash
git clone https://github.com/shengyang998/agent-memory.git
cd agent-memory
./install.sh
```

Or install directly with `uv` or `pip`:

```bash
uv tool install git+https://github.com/shengyang998/agent-memory.git
# or: pip install .
```

### Wire your harnesses

Preview all config edits first (makes no changes):

```bash
agent-memory install --dry-run
```

Wire all six harnesses, or only the ones you use:

```bash
agent-memory install
# or a subset:
agent-memory install --harness claude,codex,opencode
```

Existing config files are backed up once before modification (`*.bak.pre-agent-memory-install-YYYYMMDD`). User settings in `AGENTS.md` files (`~/.agents/AGENTS.md`, `~/.config/opencode/AGENTS.md`, `~/.codex/AGENTS.md`, `~/.gemini/config/AGENTS.md`), `CLAUDE.md`, hooks, and sibling MCP servers are always preserved — `agent-memory` only manages its own delimited block (`<!-- BEGIN agent-memory managed -->` … `<!-- END agent-memory managed -->`) rather than overwriting whole `AGENTS.md` files. Symlinked config/instruction files (e.g. dotfiles repos or multiple harnesses symlinked to one shared `AGENTS.md`) are updated through their resolved target without breaking the symlink, avoiding duplicate blocks or self-imports.

Verify everything with:

```bash
agent-memory status
```

Example output:

```text
Project:   /path/to/your/repo
Canonical: /Users/you/.claude/projects/-path-to-your-repo/memory
Store:     OK (120 lines / 14200 UTF-16 units, 145 hot files, 32 cold)

HARNESS    STATUS     AUTO-INJ  RULES   TOOLS   CONFLICT  MODE
----------------------------------------------------------------------------------
claude     SHARED     yes       yes     yes     no        canonical (native auto-memory)
codex      SHARED     yes       yes     yes     no        hook + MCP + AGENTS.md
opencode   SHARED     yes       yes     yes     no        plugin (opencode-claude-memory)
omp        SHARED     yes       yes     yes     no        extension + MCP + ~/.agents/AGENTS.md
kiro       SHARED     yes       yes     yes     no        SessionStart hook + MCP + global steering
agy        SHARED     yes       yes     yes     no        SessionStart hook + MCP + global AGENTS.md
```

`status` (alias `doctor`) also checks for conflicting parallel stores (Codex `[features] memories = true`, omp native memory backend, Kiro `memories.db` rows, or legacy OpenCode `codex-memory.ts`).

## CLI commands

| Command | Description |
| --- | --- |
| `agent-memory status [--json]` | Inspect wiring across all 6 harnesses and canonical store health (`doctor` alias) |
| `agent-memory install [--harness ...] [--dry-run] [--no-mcp]` | Idempotently wire rules, hooks/extensions, and MCP server |
| `agent-memory uninstall [--harness ...] [--dry-run]` | Remove `agent-memory` wiring while keeping user configs intact |
| `agent-memory path` | Print the canonical memory directory for the current git project |
| `agent-memory index` | Print canonical `MEMORY.md` |
| `agent-memory digest` | Print a bounded digest view (pinned preferences/feedback + newest project notes) |
| `agent-memory show FILE` | Show one topic file (automatically falls back to `FILE.off` for cold entries) |
| `agent-memory search QUERY` | Case-insensitive search across all hot, archived, and cold `.md.off` files |
| `agent-memory save --file ... --name ... --description ... --type ... [--title ...] [--source ...]` | Atomically write a topic file (body from stdin or `--content`) and update its index pointer under lock |
| `agent-memory index-add FILE` | Add an existing topic file to the index |
| `agent-memory check` | Validate links, UTF-16 budget, duplicates, orphans, and cold files |
| `agent-memory sync` | Read-only validation + refresh cached `digest.md` and `health.json` |
| `agent-memory reconcile` | Repair stale archive pointers, orphaned topics, and duplicate active pointers (run when idle) |
| `agent-memory compact [--write]` | Dry-run or apply index compaction under 20,000 UTF-16 units |
| `agent-memory cold [--write]` | Dry-run or move oldest archived `project`/`reference` files to `.md.off` |
| `agent-memory dream [--days N] [--limit N]` | Read-only review of date-sensitive notes, unresolved local path refs, and missing provenance |
| `agent-memory hook {codex,agy,kiro,omp,raw} [--json] [--max-units N]` | Fail-open `SessionStart` hook formatter |
| `agent-memory mcp` | Run the stdio JSON-RPC 2.0 MCP server |

All store commands accept `--root PATH` to target a project directory other than `cwd`.

## MCP server tools

`agent-memory mcp` exposes six tools over stdio JSON-RPC 2.0:

- `memory_path` — resolve canonical memory directory for a project
- `memory_digest` — read bounded project memory digest
- `memory_search` — search all hot, archived, and cold `.md.off` files
- `memory_show` — read a single topic file (with `.md.off` fallback)
- `memory_save` — atomically write/update a topic file + single-line index pointer under lock
- `memory_check` — run read-only store health diagnostics

## Environment variables

- `CLAUDE_CONFIG_DIR` — override `~/.claude` as the root of canonical stores
- `AGENT_MEMORY_HOME` — override `~/.agents` for cached `digest.md`, `health.json`, and lockfile

## Optional periodic sync (macOS)

See [examples/launchd-sync.plist.example](examples/launchd-sync.plist.example) for a read-only hourly `launchd` job template that runs `agent-memory sync` and refreshes cached health/digest metadata.

## Development

```bash
uv run pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
