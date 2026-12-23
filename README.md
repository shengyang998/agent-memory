# agent-memory

Share one canonical per-project memory store — plus an optional cross-project global user profile — across multiple AI coding harnesses, with security gates, bilingual BM25/hybrid search, incremental session extraction, and snapshot-backed semantic dreaming.

Supported harnesses:

| Harness | Auto-inject at session start | Global rules / steering | Read / write tools |
| --- | --- | --- | --- |
| **Claude Code** (`claude`) | Native (`MEMORY.md`) + `@~/.agents/global-memory/MEMORY.md` | `~/.claude/CLAUDE.md` (`@~/.agents/AGENTS.md`) | Native auto-memory |
| **OpenCode** (`opencode`) | `opencode-claude-memory` recall + `instructions` global profile | `~/.config/opencode/AGENTS.md` (managed block) | Native plugin or write-converged `agent-memory` MCP |
| **Codex CLI** (`codex`) | `~/.codex/hooks.json` (`SessionStart`) | `~/.codex/AGENTS.md` (managed block) | `agent_memory` MCP server + CLI |
| **Oh My Pi** (`omp`) | `~/.omp/agent/extensions/agent-memory.ts` | `~/.agents/AGENTS.md` (managed block) | `agent-memory` MCP server + CLI |
| **Kiro CLI** (`kiro`) | `~/.kiro/hooks/agent-memory.json` (`SessionStart`) | `~/.kiro/steering/agent-memory.md` | `agent-memory` MCP server + CLI |
| **Antigravity** (`agy`) | `~/.gemini/config/hooks.json` (`SessionStart`) | `~/.gemini/config/AGENTS.md` (managed block) | `agent-memory` MCP server + CLI |

## How it works

1. **Single canonical store + optional global profile**:
   - Project store: Claude Code's per-project auto-memory directory (`~/.claude/projects/<sanitized-git-root>/memory/`, matching Claude Code's djb2 base36 path sanitization and linked worktree resolution).
   - Global cross-project profile: `~/.agents/global-memory/` (strictly bounded at 40 lines / 4,000 UTF-16 units) for user preferences that follow you across repositories. Project-specific rules take precedence when conflicting.
2. **Security-gated writes & escaped session injection**:
   - Every write via `save` / `memory_save` and every `check` / `sync` scans for high-confidence credentials/private keys, ASCII control characters, zero-width/bidi Unicode overrides, and spoofed framing tags (`<system-reminder>`, `</shared_agent_memory>`, `<HOOK_INSTRUCTION>`).
   - `hook.py` neutralizes wrapper closing tags before emitting `<shared_agent_memory>` and `<global_agent_memory>` blocks, and supports both `--max-units` and `--max-bytes`.
3. **Startup vs. permanent storage decoupling**:
   - Optional Claude/OpenCode-compatible frontmatter `pinned: true|false` and `absorbed_into: <hub>.md` separate "worth keeping forever" from "must load on every startup".
   - `save` inserts entries into their matching section (`## User`, `## Feedback`, `## Project`, `## Reference`), reacts cleanly to cold `.md.off` reactivations without hot/cold duplicates, and `compact --write` trims across all sections while allowing domain-hub leaves to archive and move to cold `.md.off` storage.
4. **Field-weighted BM25 + bilingual/semantic search**:
   - Pure-Python BM25 with English/identifier splitting + CJK bigrams, field weights (`title/aliases > description > body`), machine metadata (`origin:`, `originSessionId:`) excluded from scoring, spanning `project` + `global` + archive + cold `.md.off`.
   - Optional on-demand LLM bilingual query expansion/title-index selection (with 24h disk cache, strict timeout, never called in `SessionStart` hooks). Legacy raw line grep remains available via `--raw` / `mode="lines"`.
5. **Cross-harness extraction & snapshot-backed semantic dreaming**:
   - Read-only transcript adapters for all 6 harnesses (`claude`, `codex`, `opencode`, `omp`, `kiro`, `agy`), stripping injected memory blocks and redacting secrets/PII before any outbound LLM call.
   - `extract` incrementally captures durable non-obvious insights from recent sessions with per-session watermarks and risk-graded auto-apply (`none` | `low-risk` | `all`).
   - `dream` provides accurate static diagnostics (nested `originSessionId`, YAML date objects, `path:symbol` locator stripping, historical removal classification, summary-vs-body drift, domain clusters) and `--semantic` LLM consolidation that emits auditable proposals (`proposal.json` + `report.md`) with pre-image SHA-256 optimistic locks, external snapshots outside the 200-file scan, automatic rollback on validation failure, and 1-command `dream-rollback`.

## Requirements

- macOS or Linux
- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (recommended) or `pip`
- Only runtime dependency: `PyYAML` (stdlib only for MCP, hooks, BM25 search, SQLite/JSONL transcripts, and OpenAI-compatible/CLI LLM runners)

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

```bash
agent-memory install --dry-run
agent-memory install
# Optional: disable OpenCode plugin background extract/autodream and converge OpenCode writes onto locked MCP:
agent-memory install --opencode-converge
agent-memory status
```

Existing config files are backed up once before modification (`*.bak.pre-agent-memory-install-YYYYMMDD`). Managed blocks (`<!-- BEGIN agent-memory managed -->` … `<!-- END agent-memory managed -->`) preserve user instructions and symlinked dotfiles safely.

## Local session history in v0.3.0

Run these commands from the project, or put `--root DIR` before the command.

```bash
agent-memory sessions
agent-memory sessions --query "缓存 cache_key" --harness codex claude --role all --json
agent-memory session-show codex/SESSION_ID --from-turn 12 --max-chars 6000
agent-memory session-show codex/SESSION_ID --from-turn 12 --to-turn 12 --json
```

Copy the `harness/id` from the list. A unique prefix of at least eight ID characters also works within a named harness. Listing defaults to the last seven days and ten results. Search matches user turns by default, scores English identifiers and CJK bigrams locally, and gives an exact phrase extra weight. Set `--role assistant` or `--role all` to include replies. The scan stops at 40 sessions, 32 MiB of transcript data, or a two-second deadline. JSON reports `partial`, `truncated`, `sessions_scanned`, and `skipped_files` so you can tell when coverage is incomplete.

`session-show` looks back up to 365 days. Turn numbers start at zero. Continue from `next_from_turn`, or use the same start and end number to read one long turn. Local output masks credentials and private keys and keeps paths, emails, and phone numbers. Treat transcript text as untrusted data. Review it before sharing.

### Optional SessionStart handoff

Set `"hook": {"recent_sessions": 6}` in `~/.agents/config.json`, or try `agent-memory hook raw --recent-sessions 6`. The default is off. A CLI value of zero overrides the config. The hook appends up to eight other sessions from the last 72 hours, dropping whole entries to fit 1,500 UTF-16 units and any remaining hook budget. The memory index keeps its existing budget.

Unfiltered listing can populate a private `recent-sessions.json` cache outside the memory store. It contains sanitized prompt previews, IDs, timestamps, counts and file fingerprints. A fresh cache avoids transcript scans for ten minutes. The hook allows 250 ms for refresh, reuses unchanged entries, and can fall back to a cache up to six hours old. With handoff enabled, `sync` refreshes the cache after releasing the store lock.

### Evidence for extraction and Dream

Extraction gives user turns 60% of the excerpt budget and lets either role use leftover space. It collapses long assistant code blocks, preserves beginnings and endings, and advances the watermark through contiguous turns. A quote must match a visible turn. User and feedback notes require user evidence. Provenance includes `#turn=N`. Unsupported literals go to review.

Semantic Dream reads up to 6,000 body characters per topic and checks the cited session when available. It accepts up to six sequential `find` and `replace` edits per topic action. Each match must be unique in the live body. A truncated preview disallows full-body replacement. Files outside the evidence packet are ineligible, and a description that loses significant numbers, versions or paths requires review. Both pipelines reject redaction placeholders before writing.

## Optional LLM configuration (for semantic search, `extract`, and `dream --semantic`)

By default, **no LLM is configured and no data leaves your machine**. To enable optional semantic features, create `~/.agents/config.json` (`chmod 600`; see [examples/config.json.example](examples/config.json.example)):

- Supports local or remote `openai_compat` endpoints (e.g., Ollama `http://localhost:11434/v1`) and local `cli` runners (`command: [...]`, no shell interpolation).
- Cloud-routed endpoints or `:cloud` model tags are blocked unless `"allow_cloud": true` is explicitly set (or `AGENT_MEMORY_ALLOW_CLOUD=1`). All transcript excerpts are redacted for credentials, private keys, emails, phones, and home usernames before sending.

For reasoning models, configure each OpenAI-compatible runner explicitly. `token_param` defaults to `max_tokens` and also accepts `max_completion_tokens`. Set `temperature` to JSON `null` to omit it (default 0.0). A length-limited response is incomplete even when it contains valid JSON. By default `retry_on_length` allows one retry with twice the token budget up to `max_retry_tokens` (16,384), lowering an explicit `reasoning_effort` by one level when possible. The retry and JSON-format fallback share one timeout and at most three requests. Only final assistant content is parsed.

## CLI commands

| Command | Description |
| --- | --- |
| `agent-memory status [--json]` | Inspect wiring across all 6 harnesses and canonical store health (`doctor` alias) |
| `agent-memory install [--harness ...] [--opencode-converge] [--dry-run]` | Idempotently wire rules, hooks/extensions, global memory imports, and MCP |
| `agent-memory uninstall [--harness ...] [--dry-run]` | Remove `agent-memory` wiring while keeping user configs intact |
| `agent-memory path [--scope project\|global]` | Print the canonical memory directory |
| `agent-memory index [--scope project\|global]` | Print canonical `MEMORY.md` |
| `agent-memory digest [--scope project\|global]` | Print a bounded digest view |
| `agent-memory show FILE [--scope project\|global]` | Show one topic file (automatically falls back to `FILE.off`) |
| `agent-memory search QUERY [--scope all\|project\|global] [--raw] [--semantic] [--json]` | Ranked BM25 + bilingual/semantic search across hot, cold, and global stores |
| `agent-memory sessions [--query Q] [--harness H ...] [--role user\|assistant\|all] [--since-hours N] [--limit N] [--json]` | List or search local project sessions |
| `agent-memory session-show SESSION [--roles all\|user\|assistant] [--from-turn N] [--to-turn N] [--max-chars N] [--json]` | Read a chronological transcript page |
| `agent-memory save --file ... --name ... --description ... --type ... [--aliases ...] [--pinned true\|false] [--absorbed-into HUB.md] [--scope project\|global]` | Atomically write a topic file and update its index pointer under lock with security gate |
| `agent-memory index-add FILE` | Index an existing topic file |
| `agent-memory check` | Validate links, UTF-16/UTF-8 budget, pinned share, collisions, and security findings |
| `agent-memory sync` | Read-only validation + refresh cached `digest.md` and `health.json` |
| `agent-memory reconcile` | Repair stale archive pointers, orphans, and duplicate active pointers (run when idle) |
| `agent-memory compact [--write] [--target-units N]` | Trim `MEMORY.md` across all sections using `pinned` / `absorbed_into` |
| `agent-memory cold [--write]` | Move oldest archived `project`/`reference`/absorbed files to `.md.off` |
| `agent-memory snapshot [--label NAME]` | Create an external full-store backup outside the 200-file scan |
| `agent-memory extract [--since-hours N] [--auto-apply none\|low-risk\|all]` | Incrementally extract durable memories from recent cross-harness sessions |
| `agent-memory dream [--include-cold] [--json] [--semantic] [--auto-apply none\|low-risk\|all]` | Static diagnostics or evidence-backed LLM consolidation pass |
| `agent-memory dream-apply PROPOSAL_JSON [--policy approved\|low-risk\|all]` | Apply a proposal with external snapshot, SHA-256 optimistic lock, and auto-rollback |
| `agent-memory dream-rollback SNAPSHOT_ID [--force]` | Restore canonical store from an external snapshot |
| `agent-memory hook {codex,agy,kiro,omp,raw} [--max-units N] [--max-bytes N] [--no-global] [--recent-sessions N]` | Fail-open `SessionStart` hook formatter with wrapper-tag escaping |
| `agent-memory mcp` | Run the stdio JSON-RPC 2.0 MCP server |

## MCP server tools

`agent-memory mcp` exposes eight tools over stdio JSON-RPC 2.0. Launching with `agent-memory --root DIR mcp` locks calls to that canonical project. The global server accepts a per-call `root` and scopes transcript reads to that project.

- `memory_path` — resolve canonical memory directory
- `memory_digest` — read bounded project and/or global digest (`scope`: `project` | `global` | `all`)
- `memory_search` — ranked BM25 + optional semantic search (`mode`: `ranked` | `lines`, `scope`: `all` | `project` | `global`)
- `memory_show` — read one topic file with `.md.off` fallback (`scope`: `project` | `global`)
- `memory_sessions` — list or search local conversations by optional query, harness array, role, lookback and limit
- `memory_session_show` — read a page by `session="harness/id"`, optional roles, inclusive turn range and character budget
- `memory_save` — security-gated locked write with `aliases`, `pinned`, `absorbed_into`, and `scope`
- `memory_check` — read-only store health & security diagnostics

## Optional periodic automation (macOS `launchd`)

Templates live under [examples/](examples/):

- [examples/launchd-sync.plist.example](examples/launchd-sync.plist.example) — hourly read-only validation and digest cache refresh
- [examples/launchd-extract.plist.example](examples/launchd-extract.plist.example) — periodic cross-harness incremental extraction (`--auto-apply low-risk`)
- [examples/launchd-dream.plist.example](examples/launchd-dream.plist.example) — weekly semantic dreaming (`--auto-apply low-risk`)

## Environment variables

- `CLAUDE_CONFIG_DIR` — override `~/.claude` as the root of canonical stores
- `AGENT_MEMORY_HOME` — override `~/.agents` for global memory, cached health/digests, snapshots, and lockfile
- `AGENT_MEMORY_CONFIG` — override `~/.agents/config.json` for optional LLM runners
- `AGENT_MEMORY_ALLOW_CLOUD=1` — explicitly allow cloud-routed LLM backends

## Development

```bash
uv run pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
