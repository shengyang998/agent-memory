"""Command-line entrypoint for agent-memory."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
from pathlib import Path

from . import __version__, core, dream_engine, extract, search as search_mod, sessions, transcripts
from .harnesses import (
    HarnessEnv,
    format_status_table,
    inspect_harnesses,
    install_harnesses,
    normalize_harnesses,
    uninstall_harnesses,
)
from .hook import run_hook
from .mcp_server import serve_mcp


def resolve_bin_path(argv0: str | None = None) -> Path:
    """Locate the executable CLI path without dereferencing tool-bin symlinks."""
    raw = argv0 if argv0 is not None else (sys.argv[0] if sys.argv else "")
    if raw:
        candidate = Path(raw)
        if candidate.name in {"agent-memory", "agent-memory.exe"}:
            if not candidate.is_absolute():
                found = shutil.which(raw)
                if found:
                    return Path(os.path.abspath(found))
            return Path(os.path.abspath(candidate))
    found = shutil.which("agent-memory")
    if found:
        return Path(os.path.abspath(found))
    return Path.home() / ".local" / "bin" / "agent-memory"


def _parse_optional_bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    val = raw.strip().lower()
    if val in {"true", "1", "yes"}:
        return True
    if val in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("expected 'true' or 'false'")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-memory",
        description="Share one canonical project memory store across AI coding harnesses.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument("--root", help="project starting directory (default: cwd)")
    sub = parser.add_subparsers(dest="command", required=True)

    path_p = sub.add_parser("path", help="print canonical memory directory for project or global profile")
    path_p.add_argument("--scope", choices=["project", "global"], default="project")

    idx_p = sub.add_parser("index", help="print canonical MEMORY.md")
    idx_p.add_argument("--scope", choices=["project", "global"], default="project")

    dig_p = sub.add_parser("digest", help="print bounded digest view of MEMORY.md")
    dig_p.add_argument("--scope", choices=["project", "global"], default="project")

    sub.add_parser("check", help="validate store links, budget, security, and file counts")
    sub.add_parser("sync", help="validate store and refresh cached digest/health")
    sub.add_parser("reconcile", help="repair stale archive pointers, orphans, and duplicates")

    search_p = sub.add_parser("search", help="ranked BM25 + optional semantic search across hot, cold, and global stores")
    search_p.add_argument("query")
    search_p.add_argument("--scope", choices=["all", "project", "global"], default="all")
    search_p.add_argument("--raw", action="store_true", help="use legacy line-grep output")
    search_p.add_argument("--semantic", action="store_true", help="enable LLM bilingual query expansion/selection")
    search_p.add_argument("--no-cold", action="store_true", help="exclude .md.off cold files")
    search_p.add_argument("--limit", type=int, default=20)
    search_p.add_argument("--json", action="store_true", dest="as_json")

    compact = sub.add_parser("compact", help="compact MEMORY.md under the startup budget")
    compact.add_argument("--write", action="store_true")
    compact.add_argument("--target-units", type=int, default=core.COMPACT_TARGET_UNITS)

    cold = sub.add_parser("cold", help="move oldest archived project/reference/absorbed bodies to .md.off")
    cold.add_argument("--write", action="store_true")

    dream = sub.add_parser("dream", help="offline memory review (static diagnostics or --semantic LLM consolidation)")
    dream.add_argument("--days", type=int, default=90)
    dream.add_argument("--limit", type=int, default=20)
    dream.add_argument("--include-cold", action="store_true")
    dream.add_argument("--json", action="store_true", dest="as_json")
    dream.add_argument("--semantic", action="store_true", help="run LLM semantic consolidation pass")
    dream.add_argument("--max-candidates", type=int, default=8)
    dream.add_argument("--auto-apply", choices=["none", "low-risk", "all"], default="none")
    dream.add_argument("--allow-global", action="store_true")

    dapply = sub.add_parser("dream-apply", help="apply a verified semantic dream proposal with snapshot & SHA-256 locks")
    dapply.add_argument("proposal", help="path to proposal.json")
    dapply.add_argument("--policy", choices=["low-risk", "approved", "all"], default="low-risk")
    dapply.add_argument("--allow-global", action="store_true")
    dapply.add_argument("--max-actions", type=int, default=dream_engine.MAX_ACTIONS_PER_RUN)

    droll = sub.add_parser("dream-rollback", help="restore canonical store from an external snapshot")
    droll.add_argument("snapshot_id", help="snapshot directory name under ~/.agents/projects/<key>/snapshots/")
    droll.add_argument("--force", action="store_true")
    droll.add_argument("--include-global", action="store_true", help="also restore ~/.agents/global-memory from snapshot")

    snap = sub.add_parser("snapshot", help="create an external backup snapshot outside the 200-file memory scan")
    snap.add_argument("--label", default="manual")

    ls = sub.add_parser("sessions", help="list or search local project sessions")
    ls.add_argument("--query")
    ls.add_argument("--harness", nargs="+", action="extend", choices=transcripts.ALL_TRANSCRIPT_HARNESSES)
    ls.add_argument("--role", choices=["user", "assistant", "all"], default="user")
    ls.add_argument("--since-hours", type=float, default=168)
    ls.add_argument("--limit", type=int, default=10)
    ls.add_argument("--json", action="store_true", dest="as_json")

    page = sub.add_parser("session-show", help="read a local project transcript")
    page.add_argument("session")
    page.add_argument("--roles", choices=["user", "assistant", "all"], default="all")
    page.add_argument("--from-turn", type=int, default=0)
    page.add_argument("--to-turn", type=int)
    page.add_argument("--max-chars", type=int, default=12000)
    page.add_argument("--json", action="store_true", dest="as_json")

    ext_p = sub.add_parser("extract", help="incrementally extract durable memories from recent cross-harness sessions")
    ext_p.add_argument("--harness", action="append", default=None)
    ext_p.add_argument("--since-hours", type=float, default=48.0)
    ext_p.add_argument("--max-sessions", type=int, default=10)
    ext_p.add_argument("--auto-apply", choices=["none", "low-risk", "all"], default="none")
    ext_p.add_argument("--max-writes", type=int, default=extract.MAX_WRITES_PER_RUN)
    ext_p.add_argument("--json", action="store_true", dest="as_json")

    show = sub.add_parser("show", help="print one topic file (falls back to .md.off)")
    show.add_argument("file")
    show.add_argument("--scope", choices=["project", "global"], default="project")

    save = sub.add_parser("save", help="atomically write topic file and update index under lock with security gate")
    save.add_argument("--file", required=True)
    save.add_argument("--name", required=True)
    save.add_argument("--description", required=True)
    save.add_argument("--type", required=True, dest="kind")
    save.add_argument("--title")
    save.add_argument("--source")
    save.add_argument("--aliases", default=None, help="comma-separated bilingual search aliases")
    save.add_argument("--pinned", type=_parse_optional_bool, default=None, help="true or false")
    save.add_argument("--absorbed-into", default=None, dest="absorbed_into", help="domain hub filename")
    save.add_argument("--scope", choices=["project", "global"], default="project")
    save.add_argument("--content", default=None)

    index_add = sub.add_parser("index-add", help="index an existing topic file")
    index_add.add_argument("file")
    index_add.add_argument("--title", default=None)
    index_add.add_argument("--description", default=None)

    status_p = sub.add_parser("status", aliases=["doctor"], help="inspect memory wiring across harnesses")
    status_p.add_argument("--json", action="store_true", dest="as_json")

    install_p = sub.add_parser("install", help="wire hooks, extensions, rules, and MCP for harnesses")
    install_p.add_argument("--harness", action="append", default=None)
    install_p.add_argument("--dry-run", action="store_true")
    install_p.add_argument("--no-mcp", action="store_true")
    install_p.add_argument(
        "--opencode-converge",
        action="store_true",
        help="disable OpenCode plugin background extract/autodream and route writes through locked agent-memory MCP",
    )

    uninstall_p = sub.add_parser("uninstall", help="remove agent-memory wiring from harnesses")
    uninstall_p.add_argument("--harness", action="append", default=None)
    uninstall_p.add_argument("--dry-run", action="store_true")

    hook_p = sub.add_parser("hook", help="run fail-open SessionStart hook for a harness")
    hook_p.add_argument("harness", choices=["codex", "agy", "kiro", "omp", "raw"])
    hook_p.add_argument("--json", action="store_true", dest="as_json")
    hook_p.add_argument("--max-units", type=int, default=None)
    hook_p.add_argument("--max-bytes", type=int, default=None)
    hook_p.add_argument("--recent-sessions", type=int)
    hook_p.add_argument("--no-global", action="store_true")

    sub.add_parser("mcp", help="run stdio JSON-RPC 2.0 MCP server")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except (AttributeError, ValueError):
        pass

    parser = build_parser()
    args = parser.parse_args(argv)
    bin_path = resolve_bin_path()

    if args.command == "hook":
        return run_hook(
            core,
            args.harness,
            explicit_root=args.root,
            as_json=args.as_json,
            max_units=args.max_units,
            max_bytes=args.max_bytes,
            include_global=not args.no_global,
            recent_sessions=args.recent_sessions,
            bin_path=str(bin_path),
        )
    if args.command == "mcp":
        return serve_mcp(core, default_root=args.root)
    if args.command in ("status", "doctor", "install", "uninstall"):
        env = HarnessEnv(bin_path=bin_path)
        if args.command in ("status", "doctor"):
            root = core.project_root(args.root)
            report = inspect_harnesses(core, root, env=env)
            if args.as_json:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                sys.stdout.write(format_status_table(report))
            return 0 if report["ok"] else 1
        try:
            targets = normalize_harnesses(args.harness)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if args.command == "install":
            rc, msgs, errs = install_harnesses(
                targets,
                env=env,
                dry_run=args.dry_run,
                with_mcp=not args.no_mcp,
                opencode_converge=args.opencode_converge,
            )
            for msg in msgs:
                print(msg)
            for err in errs:
                print(f"ERROR: {err}", file=sys.stderr)
            return rc
        if args.command == "uninstall":
            rc, msgs, errs = uninstall_harnesses(targets, env=env, dry_run=args.dry_run)
            for msg in msgs:
                print(msg)
            for err in errs:
                print(f"ERROR: {err}", file=sys.stderr)
            return rc

    root = core.project_root(args.root)
    core.guard_overrides(root)

    if args.command in ("sessions", "session-show"):
        try:
            if args.command == "sessions":
                result = sessions.list_or_search_sessions(
                    root, query=args.query, harnesses=args.harness, role=args.role,
                    since_hours=args.since_hours, limit=args.limit,
                )
            else:
                result = sessions.show_session(
                    root, args.session, roles=args.roles, from_turn=args.from_turn,
                    to_turn=args.to_turn, max_chars=args.max_chars,
                )
        except ValueError as exc:
            if args.as_json:
                print(json.dumps({"error": str(exc)}))
            else:
                print(str(exc), file=sys.stderr)
            return 1
        if args.as_json:
            print(json.dumps(result, ensure_ascii=False))
        elif args.command == "session-show":
            print(result["content"])
        else:
            for entry in result["results"]:
                print(f'{entry["updated_at"]} {entry["session"]} ({entry["user_turns"]} user turns)')
                print("  " + entry["first_user_prompt"])
                if "last_user_prompt" in entry:
                    print("  " + entry["last_user_prompt"])
                for hit in entry.get("snippets", []):
                    print(f'  [{hit["turn"]}:{hit["role"]}] {hit["text"]}')
        if not args.as_json and result["partial"]:
            print("Partial results (scan limit reached or files unavailable).", file=sys.stderr)
        return 0

    if args.command == "path":
        return core.cmd_path(root, scope=args.scope)
    if args.command == "index":
        return core.cmd_index(root, scope=args.scope)
    if args.command == "digest":
        return core.cmd_digest(root, scope=args.scope)
    if args.command == "show":
        return core.cmd_show(root, args.file, scope=args.scope)
    if args.command == "search":
        if args.raw:
            res = search_mod.search_lines(
                root,
                args.query,
                scope=args.scope,
                limit=args.limit,
                include_cold=not args.no_cold,
            )
            if args.as_json:
                print(json.dumps(res, ensure_ascii=False, indent=2))
                return 0 if res["hits"] else 1
            if not res["hits"]:
                print(f"no matches for {args.query!r}", file=sys.stderr)
                return 1
            print("\n".join(res["hits"]))
            return 0
        payload = search_mod.search_ranked(
            root,
            args.query,
            scope=args.scope,
            limit=args.limit,
            include_cold=not args.no_cold,
            semantic=args.semantic,
        )
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            sys.stdout.write(search_mod.format_ranked_results(payload))
        return 0 if payload["results"] else 1
    if args.command == "check":
        return core.cmd_check(root)
    if args.command == "sync":
        return core.cmd_sync(root)
    if args.command == "reconcile":
        with core.Lock():
            try:
                mdir = core.expected_memory_dir(root)
                removed = core.reconcile_archive(mdir)
                added = core.reconcile_orphans(mdir)
                duplicate_removed, duplicate_changed = core.reconcile_index_duplicates(mdir)
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                print(f"reconcile failed: {exc}", file=sys.stderr)
                return 1
        print(
            f"reconciled: removed {removed} stale archive pointers, "
            f"restored {added} orphaned topic pointers, "
            f"removed {duplicate_removed} duplicate active pointers, "
            f"rewrote {duplicate_changed} spellings"
        )
        return 0
    if args.command == "compact":
        return core.compact_index(root, args.write, target_units=args.target_units)
    if args.command == "cold":
        return core.cold_store(root, args.write)
    if args.command == "snapshot":
        snap_dir = dream_engine.create_external_snapshot(root, label=args.label)
        print(json.dumps({"ok": True, "snapshot_id": snap_dir.name, "path": str(snap_dir)}))
        return 0
    if args.command == "dream":
        if args.days <= 0 or args.limit <= 0:
            print("--days and --limit must be positive", file=sys.stderr)
            return 2
        if args.semantic:
            res = dream_engine.run_semantic_dream(
                root,
                days=args.days,
                include_cold=args.include_cold,
                max_candidates=args.max_candidates,
                auto_apply=args.auto_apply,
                allow_global=args.allow_global,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get("ok") else 1
        return core.dream_report(
            root,
            args.days,
            args.limit,
            include_cold=args.include_cold,
            as_json=args.as_json,
        )
    if args.command == "dream-apply":
        res = dream_engine.apply_proposal(
            root,
            Path(args.proposal).expanduser(),
            policy=args.policy,
            allow_global=args.allow_global,
            max_actions=args.max_actions,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1
    if args.command == "dream-rollback":
        res = dream_engine.rollback_snapshot(
            root,
            args.snapshot_id,
            force=args.force,
            include_global=args.include_global,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1
    if args.command == "extract":
        try:
            targets = normalize_harnesses(args.harness) if args.harness else None
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        res = extract.run_extract(
            root,
            harnesses=targets,
            since_hours=args.since_hours,
            max_sessions=args.max_sessions,
            auto_apply=args.auto_apply,
            max_writes=args.max_writes,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1
    if args.command == "save":
        content = args.content if args.content is not None else sys.stdin.read()
        return core.cmd_save(
            root,
            args.file,
            args.name,
            args.description,
            args.kind,
            args.title,
            content,
            args.source,
            aliases=args.aliases,
            pinned=args.pinned,
            absorbed_into=args.absorbed_into,
            scope=args.scope,
        )
    if args.command == "index-add":
        return core.cmd_index_add(root, args.file, args.title, args.description)
    return 2
