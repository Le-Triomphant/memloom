"""Offline read-only extractor for local AI coding assistant session logs.

Supports reading local session stores (SQLite, JSONL, and multi-frame zstd JSONL)
without calling external APIs or modifying source databases or vault/.

All extracted text passes through `agent_memory.security.scan_and_guard(..., mode="redact")`
before being written to disk.

Outputs (default: ./cache/importers/{source}/):
  - extracted.jsonl     : unified sanitized session records
  - sessions_index.json : discovery/filter stats + per-session metadata (no body)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

try:
    from agent_memory.security import scan_and_guard
except ImportError:
    _SRC_DIR = Path(__file__).resolve().parents[2] / "src"
    if str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))
    from agent_memory.security import scan_and_guard  # noqa: E402

_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"

DEFAULT_EXCLUDE_DIR_PATTERNS: tuple[str, ...] = ()

_INJECTED_USER_PREFIXES = (
    "# Environment\n",
    "# Environment\r\n",
    "You are powered by the model named ",
    "The following deferred tools are ",
    "The TodoWrite tool hasn't been used",
    "Base directory for this skill:",
    "Output token limit hit.",
    "The previous model response was ",
    "<system-reminder>",
    "<system_message>",
)

_PROBE_ONLY_RE = re.compile(
    r"^(?:ok|okay|hi|hello|ping|test|testing|你好|测试|在吗|q|1|只回复\s*ok.*|reply\s+ok.*|say\s+ok.*)[\s!！。.？?]*$",
    re.IGNORECASE,
)


@dataclass
class SessionRecordMeta:
    source: str
    session_id: str
    title: str = ""
    directory: str = ""
    source_file: str = ""
    first_timestamp: str = ""
    last_timestamp: str = ""
    user_turns: int = 0
    assistant_turns: int = 0
    user_chars: int = 0
    extracted_chars: int = 0
    raw_bytes: int = 0
    truncated: bool = False
    is_deleted: bool = False
    is_archived: bool = False


def resolve_default_root() -> Path:
    env_home = (
        os.environ.get("MEMLOOM_HOME", "").strip()
        or os.environ.get("AGENT_MEMORY_HOME", "").strip()
    )
    if env_home:
        return Path(env_home).resolve()
    return Path.cwd()


def compile_exclude_patterns(raw_patterns: Sequence[str] | None) -> tuple[re.Pattern[str], ...]:
    patterns: list[re.Pattern[str]] = []
    for raw in raw_patterns or ():
        s = raw.strip()
        if s:
            patterns.append(re.compile(s))
    return tuple(patterns)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ms_to_iso(val: Any) -> str:
    if isinstance(val, (int, float)) and val > 1e10:
        return datetime.fromtimestamp(val / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(val, (int, float)) and val > 1e8:
        return datetime.fromtimestamp(val, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(val, str):
        return val.strip()
    return ""


def is_excluded_directory(
    path_str: str,
    exclude_patterns: Sequence[re.Pattern[str]] = (),
) -> bool:
    if not path_str or not exclude_patterns:
        return False
    norm = path_str.replace("\\", "/")
    alt = path_str.replace("/", "\\")
    return any(p.search(norm) or p.search(alt) for p in exclude_patterns)


def is_injected_text(text: str) -> bool:
    s = text.lstrip()
    if not s:
        return True
    return any(s.startswith(pref) for pref in _INJECTED_USER_PREFIXES)


def is_probe_only(user_texts: list[str], user_chars: int) -> bool:
    if not user_texts:
        return True
    if len(user_texts) == 1:
        single = user_texts[0].strip()
        if user_chars <= 4:
            return True
        if len(single) <= 40 and _PROBE_ONLY_RE.match(single):
            return True
    return False


def finalize_text(messages: list[str], max_chars: int) -> tuple[str, bool]:
    joined = "\n\n".join(messages)
    if len(joined) <= max_chars:
        return joined, False
    head_len = int(max_chars * 0.45)
    tail_len = max_chars - head_len
    truncated_text = (
        joined[:head_len]
        + "\n\n...[middle content truncated to fit budget]...\n\n"
        + joined[-tail_len:]
    )
    return truncated_text, True


def safe_redact(text: str) -> str:
    return scan_and_guard(text, mode="redact").sanitized_text


def pseudonymize_id(raw_id: str, prefix: str = "sess") -> str:
    if not raw_id:
        return ""
    digest = hashlib.sha256(raw_id.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def sanitize_meta(meta: SessionRecordMeta) -> SessionRecordMeta:
    """Strip host paths, raw session IDs, and secrets from persisted metadata."""
    raw_dir = (meta.directory or "").strip()
    dir_token = pseudonymize_id(raw_dir.lower().replace("/", "\\").rstrip("\\"), prefix="dir") if raw_dir else ""
    src_suffix = Path(meta.source_file).suffix if meta.source_file else ""
    src_token = f"{pseudonymize_id(meta.source_file, prefix='file')}{src_suffix}" if meta.source_file else ""
    return SessionRecordMeta(
        source=meta.source,
        session_id=pseudonymize_id(meta.session_id, prefix="sess"),
        title=safe_redact(meta.title),
        directory=dir_token,
        source_file=src_token,
        first_timestamp=meta.first_timestamp,
        last_timestamp=meta.last_timestamp,
        user_turns=meta.user_turns,
        assistant_turns=meta.assistant_turns,
        user_chars=meta.user_chars,
        extracted_chars=meta.extracted_chars,
        raw_bytes=meta.raw_bytes,
        truncated=meta.truncated,
        is_deleted=meta.is_deleted,
        is_archived=meta.is_archived,
    )


def _extract_content_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        out: list[str] = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                t = b.get("text")
                if isinstance(t, str) and t.strip():
                    out.append(t.strip())
        return "\n".join(out).strip()
    return ""


def _import_zstandard() -> Any:
    try:
        import zstandard as zstd
    except ImportError as exc:
        raise RuntimeError(
            'Optional dependency "zstandard" is required for zstd session extraction. '
            'Install it with: pip install "memloom[importers]"'
        ) from exc
    return zstd


def extract_sqlite_sessions(
    db_path: Path,
    *,
    source_name: str = "sqlite",
    max_chars: int = 24000,
    include_deleted: bool = False,
    exclude_patterns: Sequence[re.Pattern[str]] = (),
    min_user_chars: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {
        "total_sessions": 0,
        "skipped_subagent": 0,
        "skipped_deleted": 0,
        "skipped_excluded_dir": 0,
        "skipped_no_user": 0,
        "skipped_probe_or_short": 0,
        "selected": 0,
    }
    if not db_path.exists():
        print(f"[skip] {source_name} database not found: {db_path}")
        return [], stats

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT id, parent_id, directory, title, time_created, time_updated, time_archived, time_deleted
            FROM session
            ORDER BY time_updated DESC
            """
        ).fetchall()
        stats["total_sessions"] = len(rows)

        selected: list[dict[str, Any]] = []
        for s in rows:
            parent_id = (s["parent_id"] or "").strip()
            if parent_id:
                stats["skipped_subagent"] += 1
                continue
            is_deleted = s["time_deleted"] is not None
            if is_deleted and not include_deleted:
                stats["skipped_deleted"] += 1
                continue
            directory = (s["directory"] or "").strip()
            if is_excluded_directory(directory, exclude_patterns):
                stats["skipped_excluded_dir"] += 1
                continue

            sid = s["id"]
            msgs = conn.execute(
                """
                SELECT m.id, m.data, m.time_created, m.sequence
                FROM message m
                WHERE m.session_id = ?
                ORDER BY m.sequence ASC, m.time_created ASC
                """,
                (sid,),
            ).fetchall()
            if not msgs:
                stats["skipped_no_user"] += 1
                continue

            parts_by_msg: dict[str, list[str]] = {}
            part_rows = conn.execute(
                """
                SELECT message_id, data
                FROM part
                WHERE session_id = ?
                ORDER BY sequence ASC, time_created ASC
                """,
                (sid,),
            ).fetchall()
            raw_bytes = 0
            for pr in part_rows:
                pdata = pr["data"]
                raw_bytes += len(pdata.encode("utf-8", errors="replace"))
                try:
                    po = json.loads(pdata)
                except json.JSONDecodeError:
                    continue
                if po.get("type") != "text" or po.get("synthetic") is True:
                    continue
                txt = po.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts_by_msg.setdefault(pr["message_id"], []).append(txt.strip())

            lines: list[str] = []
            user_texts: list[str] = []
            user_turns = 0
            assistant_turns = 0
            user_chars = 0
            first_ts = ms_to_iso(s["time_created"])
            last_ts = ms_to_iso(s["time_updated"])

            for mr in msgs:
                try:
                    md = json.loads(mr["data"])
                except json.JSONDecodeError:
                    continue
                role = md.get("role")
                if role not in ("user", "assistant"):
                    continue
                texts = parts_by_msg.get(mr["id"]) or []
                if not texts:
                    continue
                ts = ms_to_iso(mr["time_created"])
                if ts:
                    if not first_ts:
                        first_ts = ts
                    last_ts = ts

                if role == "user":
                    kept_t = [t for t in texts if not is_injected_text(t)]
                    if not kept_t:
                        continue
                    joined_u = "\n".join(kept_t).strip()
                    if not joined_u:
                        continue
                    user_texts.append(joined_u)
                    user_chars += len(joined_u)
                    user_turns += 1
                    lines.append(f"[USER {ts}]\n{safe_redact(joined_u)}")
                else:
                    joined_a = "\n".join(texts).strip()
                    if not joined_a:
                        continue
                    assistant_turns += 1
                    lines.append(f"[ASSISTANT {ts}]\n{safe_redact(joined_a)}")

            if user_turns == 0:
                stats["skipped_no_user"] += 1
                continue
            if user_chars < min_user_chars or is_probe_only(user_texts, user_chars):
                stats["skipped_probe_or_short"] += 1
                continue

            body, truncated = finalize_text(lines, max_chars=max_chars)
            meta = SessionRecordMeta(
                source=source_name,
                session_id=sid,
                title=(s["title"] or "").strip(),
                directory=directory,
                source_file=str(db_path),
                first_timestamp=first_ts,
                last_timestamp=last_ts,
                user_turns=user_turns,
                assistant_turns=assistant_turns,
                user_chars=user_chars,
                extracted_chars=len(body),
                raw_bytes=raw_bytes,
                truncated=truncated,
                is_deleted=is_deleted,
                is_archived=s["time_archived"] is not None,
            )
            selected.append({"meta": asdict(meta), "text": body})
    finally:
        conn.close()

    stats["selected"] = len(selected)
    return selected, stats


def extract_jsonl_sessions(
    proj_dir: Path,
    *,
    source_name: str = "jsonl",
    max_chars: int = 24000,
    exclude_patterns: Sequence[re.Pattern[str]] = (),
    min_user_chars: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {
        "total_sessions": 0,
        "skipped_subagent": 0,
        "skipped_excluded_dir": 0,
        "skipped_no_user": 0,
        "skipped_probe_or_short": 0,
        "selected": 0,
    }
    if not proj_dir.exists():
        print(f"[skip] {source_name} directory not found: {proj_dir}")
        return [], stats

    all_jsonls = list(proj_dir.rglob("*.jsonl"))
    top_jsonls = [p for p in all_jsonls if p.parent.parent == proj_dir]
    stats["total_sessions"] = len(all_jsonls)
    stats["skipped_subagent"] = len(all_jsonls) - len(top_jsonls)

    selected: list[dict[str, Any]] = []
    for path in sorted(top_jsonls, key=lambda p: p.stat().st_mtime, reverse=True):
        sid = path.stem
        cwd = ""
        title = ""
        lines: list[str] = []
        user_texts: list[str] = []
        user_turns = 0
        assistant_turns = 0
        user_chars = 0
        first_ts = ""
        last_ts = ""
        raw_bytes = path.stat().st_size

        with path.open("r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                rec_type = obj.get("type")
                if not cwd and isinstance(obj.get("cwd"), str) and obj["cwd"].strip():
                    cwd = obj["cwd"].strip()
                elif not cwd and rec_type == "workspace-directories":
                    dirs = obj.get("directories") or []
                    if dirs and isinstance(dirs[0], str):
                        cwd = dirs[0].strip()

                if rec_type == "last-prompt":
                    lp = obj.get("lastPrompt")
                    if isinstance(lp, str) and lp.strip() and not title:
                        title = lp.strip()[:80]
                    continue

                if rec_type not in ("user", "assistant"):
                    continue

                ts = str(obj.get("timestamp", "") or "").strip()
                if ts:
                    if not first_ts:
                        first_ts = ts
                    last_ts = ts

                msg = obj.get("message") or {}
                txt = _extract_content_text_blocks(msg.get("content"))
                if not txt:
                    continue

                if rec_type == "user":
                    if obj.get("isMeta") is True or is_injected_text(txt):
                        continue
                    if not title:
                        title = txt.replace("\n", " ")[:60]
                    user_texts.append(txt)
                    user_chars += len(txt)
                    user_turns += 1
                    lines.append(f"[USER {ts}]\n{safe_redact(txt)}")
                else:
                    assistant_turns += 1
                    lines.append(f"[ASSISTANT {ts}]\n{safe_redact(txt)}")

        if is_excluded_directory(cwd, exclude_patterns):
            stats["skipped_excluded_dir"] += 1
            continue
        if user_turns == 0:
            stats["skipped_no_user"] += 1
            continue
        if user_chars < min_user_chars or is_probe_only(user_texts, user_chars):
            stats["skipped_probe_or_short"] += 1
            continue

        body, truncated = finalize_text(lines, max_chars=max_chars)
        meta = SessionRecordMeta(
            source=source_name,
            session_id=sid,
            title=title,
            directory=cwd,
            source_file=str(path),
            first_timestamp=first_ts,
            last_timestamp=last_ts,
            user_turns=user_turns,
            assistant_turns=assistant_turns,
            user_chars=user_chars,
            extracted_chars=len(body),
            raw_bytes=raw_bytes,
            truncated=truncated,
        )
        selected.append({"meta": asdict(meta), "text": body})

    stats["selected"] = len(selected)
    return selected, stats


def _decode_all_zstd(path: Path, zstd: Any) -> bytes:
    data = path.read_bytes()
    out = bytearray()
    dctx = zstd.ZstdDecompressor()
    mv = memoryview(data)
    pos = 0
    total = len(data)
    while pos < total:
        if total - pos >= 4 and data[pos : pos + 4] == _ZSTD_MAGIC:
            obj = dctx.decompressobj()
            out.extend(obj.decompress(mv[pos:]))
            consumed = (total - pos) - len(obj.unused_data)
            if consumed <= 0:
                break
            pos += consumed
        else:
            break
    return bytes(out)


def extract_zstd_sessions(
    sessions_dir: Path,
    *,
    source_name: str = "zstd",
    max_chars: int = 24000,
    exclude_patterns: Sequence[re.Pattern[str]] = (),
    min_user_chars: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {
        "total_sessions": 0,
        "skipped_subagent": 0,
        "skipped_excluded_dir": 0,
        "skipped_no_user": 0,
        "skipped_probe_or_short": 0,
        "decode_errors": 0,
        "truncated_json_lines": 0,
        "selected": 0,
    }
    if not sessions_dir.exists():
        print(f"[skip] {source_name} directory not found: {sessions_dir}")
        return [], stats

    zstd = _import_zstandard()
    zstds = sorted(sessions_dir.rglob("*.zstd"), key=lambda p: p.stat().st_mtime, reverse=True)
    stats["total_sessions"] = len(zstds)

    selected: list[dict[str, Any]] = []
    for path in zstds:
        parent_hint = str(path.parent)
        try:
            raw = _decode_all_zstd(path, zstd)
        except Exception:  # noqa: BLE001
            stats["decode_errors"] += 1
            continue

        sid = path.parent.name
        cwd = ""
        title = ""
        delegation_depth: int | None = None
        lines: list[str] = []
        user_texts: list[str] = []
        user_turns = 0
        assistant_turns = 0
        user_chars = 0
        first_ts = ""
        last_ts = ""

        for ln in raw.decode("utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                stats["truncated_json_lines"] += 1
                continue

            ev_type = obj.get("type")
            if ev_type == "session":
                sid = str(obj.get("id") or sid).strip()
                cwd = str(obj.get("cwd") or cwd).strip()
                if "delegationDepth" in obj and obj["delegationDepth"] is not None:
                    try:
                        delegation_depth = int(obj["delegationDepth"])
                    except (TypeError, ValueError):
                        pass
                ts = ms_to_iso(obj.get("createdAt"))
                if ts and not first_ts:
                    first_ts = ts
                continue

            if ev_type not in ("user/message", "assistant/message"):
                continue

            data = obj.get("data") or {}
            ts = ms_to_iso(obj.get("time"))
            if ts:
                if not first_ts:
                    first_ts = ts
                last_ts = ts

            if ev_type == "user/message":
                src_info = data.get("source") or {}
                src_kind = src_info.get("kind")
                if src_kind and src_kind != "user":
                    continue
                txt = _extract_content_text_blocks(data.get("content"))
                if not txt or is_injected_text(txt):
                    continue
                if not title:
                    title = txt.replace("\n", " ")[:60]
                user_texts.append(txt)
                user_chars += len(txt)
                user_turns += 1
                lines.append(f"[USER {ts}]\n{safe_redact(txt)}")
            else:
                msg = data.get("message") or {}
                txt = _extract_content_text_blocks(msg.get("content"))
                if not txt:
                    continue
                assistant_turns += 1
                lines.append(f"[ASSISTANT {ts}]\n{safe_redact(txt)}")

        if delegation_depth is not None and delegation_depth > 0:
            stats["skipped_subagent"] += 1
            continue
        if is_excluded_directory(cwd, exclude_patterns) or is_excluded_directory(parent_hint, exclude_patterns):
            stats["skipped_excluded_dir"] += 1
            continue
        if user_turns == 0:
            stats["skipped_no_user"] += 1
            continue
        if user_chars < min_user_chars or is_probe_only(user_texts, user_chars):
            stats["skipped_probe_or_short"] += 1
            continue

        body, truncated = finalize_text(lines, max_chars=max_chars)
        meta = SessionRecordMeta(
            source=source_name,
            session_id=sid,
            title=title,
            directory=cwd,
            source_file=str(path),
            first_timestamp=first_ts,
            last_timestamp=last_ts,
            user_turns=user_turns,
            assistant_turns=assistant_turns,
            user_chars=user_chars,
            extracted_chars=len(body),
            raw_bytes=path.stat().st_size,
            truncated=truncated,
        )
        selected.append({"meta": asdict(meta), "text": body})

    stats["selected"] = len(selected)
    return selected, stats


def write_source_bundle(
    out_dir: Path,
    source: str,
    records: list[dict[str, Any]],
    stats: dict[str, int],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_path = out_dir / "extracted.jsonl"
    idx_path = out_dir / "sessions_index.json"

    sanitized_records: list[dict[str, Any]] = []
    for rec in records:
        raw_meta = rec["meta"]
        meta_obj = raw_meta if isinstance(raw_meta, SessionRecordMeta) else SessionRecordMeta(**raw_meta)
        safe_meta = sanitize_meta(meta_obj)
        sanitized_records.append(
            {
                "meta": asdict(safe_meta),
                "text": safe_redact(str(rec.get("text", ""))),
            }
        )

    with ext_path.open("w", encoding="utf-8") as f:
        for rec in sanitized_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_chars = sum(r["meta"]["extracted_chars"] for r in sanitized_records)
    truncated_cnt = sum(1 for r in sanitized_records if r["meta"]["truncated"])
    # Rough token estimate for mixed CJK/English transcripts plus prompt overhead.
    est_prompt_tok = int(total_chars * 0.72) + len(sanitized_records) * 420
    est_completion_tok = len(sanitized_records) * 550
    est_total_tok = est_prompt_tok + est_completion_tok

    payload = {
        "generated_at": utc_now_iso(),
        "source": source,
        "stats": stats,
        "totals": {
            "selected_sessions": len(sanitized_records),
            "truncated_sessions": truncated_cnt,
            "total_extracted_chars": total_chars,
            "est_prompt_tokens": est_prompt_tok,
            "est_completion_tokens": est_completion_tok,
            "est_total_tokens": est_total_tok,
        },
        "sessions": [r["meta"] for r in sanitized_records],
    }
    idx_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[{source}] total={stats.get('total_sessions')} selected={len(records)} "
        f"truncated={truncated_cnt} chars={total_chars:,} "
        f"est_tokens={est_total_tok:,} | stats={stats}"
    )
    print(f"  -> {ext_path}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline read-only extractor for local AI coding assistant sessions."
    )
    parser.add_argument(
        "--sources",
        default="sqlite,jsonl,zstd",
        help="Comma-separated source adapters: sqlite,jsonl,zstd",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Optional root directory (defaults to MEMLOOM_HOME / AGENT_MEMORY_HOME / cwd)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output root directory (default: <root>/cache/importers)",
    )
    parser.add_argument(
        "--sqlite-db",
        type=Path,
        default=None,
        help="Path to SQLite session database (required to extract sqlite source)",
    )
    parser.add_argument(
        "--jsonl-dir",
        type=Path,
        default=None,
        help="Path to project JSONL sessions directory (required to extract jsonl source)",
    )
    parser.add_argument(
        "--zstd-dir",
        type=Path,
        default=None,
        help="Path to multi-frame zstd sessions directory (required to extract zstd source)",
    )
    parser.add_argument(
        "--exclude-dir-regex",
        action="append",
        default=[],
        help="Regex pattern to exclude matching session directories (repeatable)",
    )
    parser.add_argument("--max-chars", type=int, default=24000)
    parser.add_argument("--min-user-chars", type=int, default=6)
    parser.add_argument("--include-deleted", action="store_true", help="Include soft-deleted SQLite sessions")
    args = parser.parse_args(argv)

    root = args.root.resolve() if args.root else resolve_default_root()
    out_root = args.out_dir.resolve() if args.out_dir else (root / "cache" / "importers")
    raw_patterns = list(DEFAULT_EXCLUDE_DIR_PATTERNS) + list(args.exclude_dir_regex)
    try:
        exclude_patterns = compile_exclude_patterns(raw_patterns)
    except re.error as exc:
        print(f"[error] invalid --exclude-dir-regex: {exc}", file=sys.stderr)
        return 2

    wanted = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
    valid = {"sqlite", "jsonl", "zstd"}
    for s in wanted:
        if s not in valid:
            print(f"[error] unknown source: {s} (valid: sqlite,jsonl,zstd)", file=sys.stderr)
            return 2

    if "zstd" in wanted and args.zstd_dir is not None and args.zstd_dir.exists():
        try:
            _import_zstandard()
        except RuntimeError as exc:
            print(f"[error] {exc}", file=sys.stderr)
            return 2

    grand_sessions = 0
    grand_chars = 0
    grand_est_tok = 0

    for src in wanted:
        if src == "sqlite":
            if args.sqlite_db is None:
                print("[skip] sqlite source requested but --sqlite-db not provided")
                continue
            recs, st = extract_sqlite_sessions(
                args.sqlite_db,
                source_name=src,
                max_chars=args.max_chars,
                include_deleted=args.include_deleted,
                exclude_patterns=exclude_patterns,
                min_user_chars=args.min_user_chars,
            )
        elif src == "jsonl":
            if args.jsonl_dir is None:
                print("[skip] jsonl source requested but --jsonl-dir not provided")
                continue
            recs, st = extract_jsonl_sessions(
                args.jsonl_dir,
                source_name=src,
                max_chars=args.max_chars,
                exclude_patterns=exclude_patterns,
                min_user_chars=args.min_user_chars,
            )
        else:
            if args.zstd_dir is None:
                print("[skip] zstd source requested but --zstd-dir not provided")
                continue
            try:
                recs, st = extract_zstd_sessions(
                    args.zstd_dir,
                    source_name=src,
                    max_chars=args.max_chars,
                    exclude_patterns=exclude_patterns,
                    min_user_chars=args.min_user_chars,
                )
            except RuntimeError as exc:
                print(f"[error] {exc}", file=sys.stderr)
                return 2

        write_source_bundle(out_root / src, src, recs, st)
        chars = sum(r["meta"]["extracted_chars"] for r in recs)
        grand_sessions += len(recs)
        grand_chars += chars
        grand_est_tok += int(chars * 0.72) + len(recs) * 970

    print(
        f"\n[SUMMARY] sources={wanted} selected_sessions={grand_sessions} "
        f"total_extracted_chars={grand_chars:,} est_total_tokens={grand_est_tok:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
