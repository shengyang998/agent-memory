"""Field-weighted BM25 + CJK bigram search with optional on-demand LLM cross-lingual expansion."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import core
from .llm import LLMError, LLMRunner, get_runner

ASCII_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_./-]*", re.IGNORECASE)
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
COLD_ARCHIVE_RE = re.compile(r"^\s*[-*]\s+(.*?)(?:\s+[—–-]\s+.*?)?\s*\(cold:\s*`([^`]+)`\)\s*$")

FIELD_WEIGHTS = {
    "title": 3.0,
    "aliases": 3.0,
    "description": 2.0,
    "body": 1.0,
}
SEARCH_CACHE_TTL_S = 24 * 3600


def tokenize(text: str) -> list[str]:
    """Tokenize English/code identifiers plus CJK bigrams (with unigram fallback)."""
    if not text:
        return []
    lowered = text.casefold()
    tokens: list[str] = []

    for m in ASCII_WORD_RE.finditer(lowered):
        word = m.group(0).strip("._/-")
        if not word:
            continue
        tokens.append(word)
        # Also emit sub-parts for snake_case / kebab-case / dot-paths
        parts = [p for p in re.split(r"[_./-]+", word) if len(p) >= 2]
        if len(parts) > 1:
            tokens.extend(parts)

    for m in CJK_RUN_RE.finditer(lowered):
        run = m.group(0)
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
            if len(run) <= 4:
                tokens.append(run)

    return tokens


def _catalog_titles_and_status(mdir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Map relative filenames (including `.md.off`) to catalog title and status."""
    titles: dict[str, str] = {}
    status: dict[str, str] = {}
    for cat_name, cat_status in (("MEMORY.md", "index"), ("MEMORY-archive.md", "archive")):
        cat_path = mdir / cat_name
        if not cat_path.is_file() or cat_path.is_symlink():
            continue
        try:
            text = cat_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            pointer = core.parse_pointer(line)
            if pointer is not None:
                rel = core.store_relative(mdir, pointer["target"])
                titles.setdefault(rel, pointer["title"])
                status.setdefault(rel, cat_status)
                continue
            cold_match = COLD_ARCHIVE_RE.match(line)
            if cold_match:
                c_title, c_target = cold_match.group(1).strip(), os.path.normpath(cold_match.group(2).strip())
                titles.setdefault(c_target, c_title)
                status[c_target] = "cold"
    return titles, status


def _fast_frontmatter_fields(front: str) -> dict[str, Any]:
    """Fast zero-PyYAML parser for search fields (name, description, type, aliases)."""
    fields = core.native_fields(front)
    out: dict[str, Any] = {
        "name": fields.get("name", ""),
        "description": fields.get("description", ""),
        "type": fields.get("type", "unknown"),
        "aliases": [],
    }
    raw_aliases = fields.get("aliases", "")
    if raw_aliases:
        if raw_aliases.startswith("[") and raw_aliases.endswith("]"):
            try:
                parsed = json.loads(raw_aliases)
                if isinstance(parsed, list):
                    out["aliases"] = [str(x).strip() for x in parsed if str(x).strip()]
                    return out
            except ValueError:
                inner = raw_aliases[1:-1]
                out["aliases"] = [
                    p.strip().strip("'\"") for p in inner.split(",") if p.strip().strip("'\"")
                ]
                return out
        out["aliases"] = [p.strip().strip("'\"") for p in raw_aliases.split(",") if p.strip().strip("'\"")]
    return out


def _collect_documents(
    root: Path,
    *,
    scope: str = "all",
    include_cold: bool = True,
) -> list[dict[str, Any]]:
    stores: list[tuple[str, Path]] = []
    if scope in {"project", "all"}:
        stores.append(("project", core.expected_memory_dir(root)))
    if scope in {"global", "all"}:
        gdir = core.global_memory_dir()
        if gdir.is_dir():
            stores.append(("global", gdir))

    docs: list[dict[str, Any]] = []
    for store_scope, mdir in stores:
        if not mdir.is_dir():
            continue
        titles, statuses = _catalog_titles_and_status(mdir)
        patterns = ["*.md", "*.md.off"] if include_cold else ["*.md"]
        paths: list[Path] = []
        for pat in patterns:
            paths.extend(mdir.rglob(pat))
        for path in sorted(set(paths)):
            if path.name in {"MEMORY.md", "MEMORY-archive.md"}:
                continue
            if path.is_symlink() or not path.is_file():
                continue
            try:
                rel = os.path.normpath(str(path.relative_to(mdir)))
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            parts = core.split_frontmatter(raw)
            body = parts[1] if parts is not None else raw
            meta = _fast_frontmatter_fields(parts[0]) if parts is not None else {}
            name = str(meta.get("name") or "")
            desc = str(meta.get("description") or "")
            aliases = meta.get("aliases") if isinstance(meta.get("aliases"), list) else []
            title = titles.get(rel) or titles.get(rel[:-4] if rel.endswith(".off") else rel) or name or Path(rel).stem
            st = "cold" if rel.endswith(".off") else statuses.get(rel, "unindexed")

            title_text = " ".join(part for part in (title, name, rel) if part)
            aliases_text = " ".join(str(a) for a in aliases)
            docs.append(
                {
                    "scope": store_scope,
                    "store_dir": str(mdir),
                    "file": rel,
                    "title": title,
                    "name": name,
                    "type": str(meta.get("type") or "unknown"),
                    "status": st,
                    "description": desc,
                    "aliases": aliases,
                    "body": body,
                    "fields": {
                        "title": title_text,
                        "aliases": aliases_text,
                        "description": desc,
                        "body": body,
                    },
                }
            )
    return docs


def _best_snippet(doc: dict[str, Any], needles: list[str]) -> str:
    lowered_needles = [n.casefold() for n in needles if n]
    for line in doc["body"].splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.casefold()
        if any(n in low for n in lowered_needles):
            return s[:220]
    if doc["description"]:
        return doc["description"][:220]
    for line in doc["body"].splitlines():
        s = line.strip()
        if s:
            return s[:220]
    return ""


def _bm25_score_docs(
    docs: list[dict[str, Any]],
    query_terms: list[str],
    raw_phrases: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[float, dict[str, Any]]]:
    if not docs or not query_terms:
        return []

    n_docs = len(docs)
    # Build weighted term frequency per document & document frequencies
    doc_weighted_tf: list[dict[str, float]] = []
    doc_lengths: list[float] = []
    df: Counter[str] = Counter()

    for doc in docs:
        wtf: dict[str, float] = {}
        total_len = 0.0
        seen_in_doc: set[str] = set()
        for field, weight in FIELD_WEIGHTS.items():
            toks = tokenize(doc["fields"][field])
            total_len += len(toks) * (weight / 2.0)
            for tok in toks:
                wtf[tok] = wtf.get(tok, 0.0) + weight
                seen_in_doc.add(tok)
        for tok in seen_in_doc:
            df[tok] += 1
        doc_weighted_tf.append(wtf)
        doc_lengths.append(max(total_len, 1.0))

    avg_dl = sum(doc_lengths) / max(n_docs, 1)
    unique_q = list(dict.fromkeys(query_terms))
    lowered_phrases = [p.casefold().strip() for p in raw_phrases if p.strip()]

    scored: list[tuple[float, dict[str, Any]]] = []
    for idx, doc in enumerate(docs):
        wtf = doc_weighted_tf[idx]
        dl = doc_lengths[idx]
        score = 0.0
        matched_terms = 0
        for term in unique_q:
            tf = wtf.get(term, 0.0)
            if tf <= 0.0:
                continue
            matched_terms += 1
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
            score += idf * (tf * (k1 + 1.0)) / max(denom, 1e-6)

        # Exact phrase bonus in title / aliases / description / body
        for phrase in lowered_phrases:
            if phrase in doc["fields"]["title"].casefold():
                score += 6.0
            elif phrase in doc["fields"]["aliases"].casefold():
                score += 6.0
            elif phrase in doc["fields"]["description"].casefold():
                score += 3.5
            elif phrase in doc["body"].casefold():
                score += 1.5

        if score > 0.0:
            # Multi-term coverage boost
            if len(unique_q) > 1 and matched_terms > 1:
                score *= 1.0 + 0.15 * (matched_terms / len(unique_q))
            scored.append((score, doc))

    scored.sort(key=lambda item: (-item[0], item[1]["status"] == "cold", item[1]["file"]))
    return scored


def _load_search_cache(root: Path) -> dict[str, Any]:
    path = core.cache_dir(root) / "search-cache.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_search_cache(root: Path, cache: dict[str, Any]) -> None:
    path = core.cache_dir(root) / "search-cache.json"
    now = time.time()
    pruned = {
        k: v
        for k, v in cache.items()
        if isinstance(v, dict) and now - float(v.get("ts", 0)) < SEARCH_CACHE_TTL_S
    }
    if len(pruned) > 200:
        ordered = sorted(pruned.items(), key=lambda kv: float(kv[1].get("ts", 0)), reverse=True)
        pruned = dict(ordered[:200])
    try:
        core.atomic_write(path, json.dumps(pruned, ensure_ascii=False, indent=2) + "\n")
    except OSError:
        pass


def _semantic_expand_and_select(
    root: Path,
    query: str,
    docs: list[dict[str, Any]],
    runner: LLMRunner,
    *,
    max_candidates: int = 60,
) -> tuple[list[str], list[str]]:
    """Ask fast LLM for bilingual expansion terms and (if needed) matching filenames from catalog."""
    catalog_sig = hashlib.sha256(
        "\n".join(f"{d['scope']}:{d['file']}:{d['title']}" for d in docs).encode("utf-8")
    ).hexdigest()[:16]
    cache_key = hashlib.sha256(f"{query.casefold()}|{catalog_sig}".encode("utf-8")).hexdigest()[:24]
    cache = _load_search_cache(root)
    entry = cache.get(cache_key)
    if isinstance(entry, dict) and time.time() - float(entry.get("ts", 0)) < SEARCH_CACHE_TTL_S:
        return list(entry.get("terms") or []), list(entry.get("files") or [])

    catalog_lines = [
        f"- {d['file']} | {d['title']} | {d['description'][:90]}"
        for d in docs[:max_candidates]
    ]
    system_prompt = (
        "You help search a personal developer memory store containing both English and Chinese notes. "
        "Given a user query and a compact catalog of files, return JSON with:\n"
        '  {"expanded_terms": ["term1", "term2", ...], "matched_files": ["file1.md", ...]}\n'
        "Rules: include 4-10 concise English and Chinese synonyms/translations/code terms in expanded_terms; "
        "in matched_files list up to 5 exact filenames from the catalog that clearly answer the query "
        "(empty list if none match). Never invent filenames."
    )
    user_prompt = f"Query: {query}\n\nCatalog (up to {max_candidates} entries):\n" + "\n".join(catalog_lines)
    try:
        resp = runner.complete_json(system_prompt, user_prompt, redact=True, timeout_s=10.0, max_tokens=1500)
    except LLMError:
        return [], []

    terms = [
        str(t).strip()
        for t in (resp.get("expanded_terms") or [])
        if isinstance(t, str) and str(t).strip()
    ][:12]
    valid_files = {d["file"] for d in docs}
    files = [
        str(f).strip()
        for f in (resp.get("matched_files") or [])
        if isinstance(f, str) and str(f).strip() in valid_files
    ][:5]

    cache[cache_key] = {"ts": time.time(), "terms": terms, "files": files}
    _save_search_cache(root, cache)
    return terms, files


def search_ranked(
    root: Path,
    query: str,
    *,
    scope: str = "all",
    limit: int = 20,
    include_cold: bool = True,
    semantic: bool = False,
    runner: LLMRunner | None = None,
) -> dict[str, Any]:
    """Run field-weighted BM25 search with optional on-demand cross-lingual LLM expansion."""
    docs = _collect_documents(root, scope=scope, include_cold=include_cold)
    query_terms = tokenize(query)
    if not query_terms and query.strip():
        query_terms = [query.strip().casefold()]

    scored = _bm25_score_docs(docs, query_terms, [query])
    semantic_used = False
    expanded_terms: list[str] = []

    need_semantic = semantic or (runner is not None and (not scored or scored[0][0] < 2.5))
    if need_semantic:
        active_runner = runner or get_runner("search")
        if active_runner is not None and docs:
            expanded_terms, selected_files = _semantic_expand_and_select(
                root, query, docs, active_runner
            )
            if expanded_terms or selected_files:
                semantic_used = True
                combined_terms = list(query_terms)
                for term in expanded_terms:
                    combined_terms.extend(tokenize(term))
                combined_phrases = [query, *expanded_terms]
                exp_scored = _bm25_score_docs(docs, combined_terms, combined_phrases)
                score_map: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {
                    (d["scope"], d["file"]): (s, d) for s, d in scored
                }
                for s, d in exp_scored:
                    key = (d["scope"], d["file"])
                    prev = score_map.get(key)
                    # Keep original lexical score slightly higher than expansion-only score.
                    adj = s * 0.9
                    if prev is None or adj > prev[0]:
                        score_map[key] = (adj, d)
                doc_by_file = {d["file"]: d for d in docs}
                for rank_i, fname in enumerate(selected_files):
                    d = doc_by_file.get(fname)
                    if d is None:
                        continue
                    key = (d["scope"], d["file"])
                    boost = 5.0 - rank_i * 0.5
                    prev = score_map.get(key)
                    if prev is None:
                        score_map[key] = (boost, d)
                    else:
                        score_map[key] = (prev[0] + boost, d)
                scored = sorted(
                    score_map.values(),
                    key=lambda item: (-item[0], item[1]["status"] == "cold", item[1]["file"]),
                )

    needles = [query, *expanded_terms, *query_terms[:6]]
    results: list[dict[str, Any]] = []
    for score, doc in scored[:limit]:
        results.append(
            {
                "scope": doc["scope"],
                "file": doc["file"],
                "title": doc["title"],
                "type": doc["type"],
                "status": doc["status"],
                "score": round(score, 2),
                "description": doc["description"],
                "snippet": _best_snippet(doc, needles),
            }
        )

    return {
        "query": query,
        "scope": scope,
        "mode": "ranked",
        "semantic_used": semantic_used,
        "expanded_terms": expanded_terms,
        "total_docs": len(docs),
        "total_matches": len(scored),
        "results": results,
    }


def search_lines(
    root: Path,
    query: str,
    *,
    scope: str = "all",
    limit: int = 100,
    include_cold: bool = True,
) -> dict[str, Any]:
    """Raw case-insensitive line grep across catalogs and topics (legacy compatible)."""
    stores: list[tuple[str, Path]] = []
    if scope in {"project", "all"}:
        stores.append(("project", core.expected_memory_dir(root)))
    if scope in {"global", "all"}:
        gdir = core.global_memory_dir()
        if gdir.is_dir():
            stores.append(("global", gdir))

    needle = query.casefold()
    hits: list[str] = []
    truncated = False
    for store_scope, mdir in stores:
        if not mdir.is_dir():
            continue
        patterns = ["*.md", "*.md.off"] if include_cold else ["*.md"]
        paths: list[Path] = []
        for pat in patterns:
            paths.extend(mdir.rglob(pat))
        for path in sorted(set(paths)):
            if not path.is_file() or path.is_symlink():
                continue
            try:
                rel = str(path.relative_to(mdir))
                prefix = f"[{store_scope}] " if scope == "all" and store_scope == "global" else ""
                for number, line in enumerate(
                    path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
                ):
                    if needle in line.casefold():
                        hits.append(f"{prefix}{rel}:{number}: {line.strip()[:300]}")
                        if len(hits) >= limit:
                            truncated = True
                            break
            except OSError:
                continue
            if truncated:
                break
        if truncated:
            break

    return {
        "query": query,
        "scope": scope,
        "mode": "lines",
        "truncated": truncated,
        "hits": hits,
    }


def format_ranked_results(payload: dict[str, Any]) -> str:
    results = payload.get("results") or []
    if not results:
        return f"No matches for {payload['query']!r} (scope={payload['scope']}, scanned {payload['total_docs']} topics)"
    lines = [
        f"Query: {payload['query']} | scope={payload['scope']} | "
        f"{len(results)}/{payload['total_matches']} matches (of {payload['total_docs']} topics)"
        + (
            f" | semantic terms: {', '.join(payload['expanded_terms'][:6])}"
            if payload.get("semantic_used") and payload.get("expanded_terms")
            else ""
        ),
        "",
    ]
    for rank, item in enumerate(results, 1):
        scope_tag = "[global] " if item["scope"] == "global" else ""
        lines.append(
            f"{rank}. {scope_tag}{item['title']} (`{item['file']}`) "
            f"[{item['type']}, {item['status']}, score={item['score']}]"
        )
        if item["description"]:
            lines.append(f"   Summary: {item['description'][:180]}")
        if item["snippet"] and item["snippet"] != item["description"]:
            lines.append(f"   Match:   {item['snippet'][:180]}")
    return "\n".join(lines) + "\n"
