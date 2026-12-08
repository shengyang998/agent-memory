"""Command-line entrypoint for agent-memory."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
from pathlib import Path

from . import __version__, core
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

    sub.add_parser("path", help="print canonical memory directory for project")
    sub.add_parser("index", help="print canonical MEMORY.md")
    sub.add_parser("digest", help="print bounded digest view of MEMORY.md")
    sub.add_parser("check", help="validate store links, budget, and file counts")
    sub.add_parser("sync", help="validate store and refresh cached digest/health")
    sub.add_parser("reconcile", help="repair stale archive pointers, orphans, and duplicates")

    search = sub.add_parser("search", help="search all topics including archive and cold .md.off")
    search.add_argument("query")

    compact = sub.add_parser("compact", help="compact MEMORY.md under the startup budget")
    compact.add_argument("--write", action="store_true")

    cold = sub.add_parser("cold", help="move oldest archived project/reference bodies to .md.off")
    cold.add_argument("--write", action="store_true")

    dream = sub.add_parser("dream", help="read-only stale, broken-reference, and provenance report")
    dream.add_argument("--days", type=int, default=90)
    dream.add_argument("--limit", type=int, default=20)

    show = sub.add_parser("show", help="print one topic file (falls back to .md.off)")
    show.add_argument("file")

    save = sub.add_parser("save", help="atomically write topic file and update index under lock")
    save.add_argument("--file", required=True)
    save.add_argument("--name", required=True)
    save.add_argument("--description", required=True)
    save.add_argument("--type", required=True, dest="kind")
    save.add_argument("--title")
    save.add_argument("--source")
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

    uninstall_p = sub.add_parser("uninstall", help="remove agent-memory wiring from harnesses")
    uninstall_p.add_argument("--harness", action="append", default=None)
    uninstall_p.add_argument("--dry-run", action="store_true")

    hook_p = sub.add_parser("hook", help="run fail-open SessionStart hook for a harness")
    hook_p.add_argument("harness", choices=["codex", "agy", "kiro", "omp", "raw"])
    hook_p.add_argument("--json", action="store_true", dest="as_json")
    hook_p.add_argument("--max-units", type=int, default=None)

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
                targets, env=env, dry_run=args.dry_run, with_mcp=not args.no_mcp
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

    if args.command == "path":
        return core.cmd_path(root)
    if args.command == "index":
        return core.cmd_index(root)
    if args.command == "digest":
        return core.cmd_digest(root)
    if args.command == "show":
        return core.cmd_show(root, args.file)
    if args.command == "search":
        return core.cmd_search(root, args.query)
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
        return core.compact_index(root, args.write)
    if args.command == "cold":
        return core.cold_store(root, args.write)
    if args.command == "dream":
        if args.days <= 0 or args.limit <= 0:
            print("--days and --limit must be positive", file=sys.stderr)
            return 2
        return core.dream_report(root, args.days, args.limit)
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
        )
    if args.command == "index-add":
        return core.cmd_index_add(root, args.file, args.title, args.description)
    return 2
