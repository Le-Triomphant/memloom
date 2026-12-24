"""Cross-OS portable sanitized export and idempotent import for Agent Memory Hub.

Deep L2 module with a narrow public surface:
- `BUNDLE_FORMAT_VERSION`
- `ExportReport`, `BundleImportReport`
- `export_portable_bundle(...)`: strictly read-only, zero-host-path-metadata, privacy-safe bundle export
- `import_portable_bundle(...)`: quota-guarded, checksum-verified, Zip-Slip-proof, idempotent import
  preserving v3 semantics (`scope`, `valid_from`/`valid_to`, `pinned`, `archived`, `lifecycle`,
  `procedural`, `settlements`) without ever silently overwriting existing `procedural` rules.

Integrity note: `manifest.json` per-file SHA-256 checksums protect against accidental corruption or
truncation. For untrusted transport across security boundaries, verify the out-of-band
`manifest_sha256` digest returned in `ExportReport` / `BundleImportReport`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from agent_memory.config import AppConfig
from agent_memory.git_vault import snapshot_vault
from agent_memory.locking import acquire_vault_lock
from agent_memory.migrations import RecordKind, SchemaVersionTooNewError, upcast_record
from agent_memory.schema import (
    SCHEMA_VERSION,
    ConsolidationRun,
    LifecycleEvent,
    MemoryEvent,
    ProceduralRule,
    ReviewQueueEntry,
    SemanticFact,
    SettlementRecord,
    compute_content_hash,
    parse_utc_iso,
    utc_now_iso,
)
from agent_memory.security import assert_safe_for_vault, scan_and_guard
from agent_memory.store import MemoryStore
from agent_memory.vault_io import (
    append_consolidation_run,
    append_episodic_archive,
    append_inbox_event,
    append_lifecycle_event,
    append_review_entry,
    append_semantic_fact,
    append_settlement,
    load_vault_state,
    parse_procedural_markdown_text,
    render_topic_markdown,
    slugify,
    write_procedural_rule,
)

BUNDLE_FORMAT_VERSION = 1

# Resource quotas defending against zip bombs / unbounded memory usage during import.
MAX_BUNDLE_MEMBERS = 10_000
MAX_BUNDLE_MEMBER_BYTES = 32 * 1024 * 1024
MAX_BUNDLE_TOTAL_BYTES = 256 * 1024 * 1024
MAX_ZIP_COMPRESSION_RATIO = 100
_ZIP_STREAM_CHUNK_BYTES = 64 * 1024

# Match embedded or standalone Windows drive paths, UNC paths, and common Unix host absolute paths.
_EMBEDDED_WIN_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z]:[\\/]|\\\\[A-Za-z0-9._-]+[\\/])[^\s\"'`<>|*?,\])};]+"
)
_EMBEDDED_UNIX_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/])/(?:Users|home|root|var|tmp|opt|mnt|Volumes|etc|srv|private|workspace|workspaces|data|app|projects)/[^\s\"'`<>|*?,\])};]+"
)
_ALLOWED_VAULT_SUBDIRS = {
    "inbox",
    "episodic",
    "working",
    "semantic",
    "procedural",
    "system",
}


@dataclass
class ExportReport:
    output_path: str
    bundle_format: Literal["zip", "dir"]
    bundle_format_version: int = BUNDLE_FORMAT_VERSION
    schema_version: int = SCHEMA_VERSION
    exclude_local_only: bool = True
    redact_content_paths: bool = False
    exported_at: str = ""
    manifest_sha256: str = ""
    events_exported: int = 0
    working_exported: int = 0
    settlements_exported: int = 0
    facts_exported: int = 0
    procedural_exported: int = 0
    lifecycle_exported: int = 0
    reviews_exported: int = 0
    runs_exported: int = 0
    excluded_local_only_items: int = 0
    excluded_related_records: int = 0
    blocked_secret_records: int = 0
    content_host_paths_detected: int = 0
    files_written: int = 0
    total_bytes: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass
class BundleImportReport:
    input_path: str
    dry_run: bool
    bundle_format_version: int = 0
    bundle_schema_version: int = 0
    exclude_local_only_bundle: bool = True
    manifest_sha256: str = ""
    events_imported: int = 0
    working_imported: int = 0
    settlements_imported: int = 0
    facts_imported: int = 0
    procedural_imported: int = 0
    procedural_routed_to_review: int = 0
    lifecycle_imported: int = 0
    reviews_imported: int = 0
    runs_imported: int = 0
    skipped_existing: int = 0
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    projection_repaired: bool = False
    rebuild_items_indexed: int = 0
    rebuild_vectors_reused: int = 0
    rebuild_pending_queued: int = 0
    warnings: list[str] = field(default_factory=list)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _serialize_jsonl(models: list[BaseModel]) -> bytes:
    lines = [
        json.dumps(m.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))
        for m in models
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _render_procedural_bytes(rule: ProceduralRule) -> bytes:
    frontmatter = {
        "id": rule.id,
        "schema_version": rule.schema_version,
        "slug": rule.slug,
        "title": rule.title,
        "tags": rule.tags,
        "source_ids": rule.source_ids,
        "approved_by": rule.approved_by,
        "approved_review_id": rule.approved_review_id,
        "created_at": rule.created_at,
        "updated_at": rule.updated_at,
        "content_hash": rule.content_hash,
        "local_only": rule.local_only,
        "pinned": rule.pinned,
        "scope": rule.scope,
    }
    yaml_block = yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()
    body = f"---\n{yaml_block}\n---\n\n# {rule.title}\n\n{rule.content.strip()}\n"
    return body.encode("utf-8")


def _replace_win_match(match: re.Match[str]) -> str:
    raw = match.group(0).rstrip(".,;:")
    suffix = match.group(0)[len(raw) :]
    name = PureWindowsPath(raw).name
    return (name or "<redacted-path>") + suffix


def _replace_unix_match(match: re.Match[str]) -> str:
    raw = match.group(0).rstrip(".,;:")
    suffix = match.group(0)[len(raw) :]
    name = PurePosixPath(raw).name
    return (name or "<redacted-path>") + suffix


def _sanitize_embedded_paths(value: str) -> str:
    """Replace standalone or embedded host-specific absolute paths with safe basenames."""
    out = _EMBEDDED_WIN_PATH_RE.sub(_replace_win_match, value)
    out = _EMBEDDED_UNIX_PATH_RE.sub(_replace_unix_match, out)
    return out


def _contains_host_path(value: str) -> bool:
    return bool(_EMBEDDED_WIN_PATH_RE.search(value) or _EMBEDDED_UNIX_PATH_RE.search(value))


def _sanitize_mapping(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_embedded_paths(obj)
    if isinstance(obj, list):
        return [_sanitize_mapping(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_mapping(v) for k, v in obj.items()}
    return obj


def _assert_safe_output_path(cfg: AppConfig, out_path: Path) -> None:
    resolved = out_path.resolve()
    for forbidden in (cfg.paths.vault_dir.resolve(), cfg.paths.cache_dir.resolve()):
        try:
            resolved.relative_to(forbidden)
            raise ValueError(
                f"Export output path '{resolved}' must not reside inside vault/ or cache/ directory '{forbidden}'."
            )
        except ValueError as exc:
            if "must not reside" in str(exc):
                raise


def _resolve_export_format(
    output_path: Path, bundle_format: Literal["auto", "zip", "dir"]
) -> Literal["zip", "dir"]:
    if bundle_format == "zip":
        return "zip"
    if bundle_format == "dir":
        return "dir"
    return "zip" if output_path.suffix.lower() == ".zip" else "dir"


def _validate_rel_posix_path(raw_path: str) -> str:
    """Strictly validate a relative POSIX bundle path against traversal, absolute paths, and non-vault files."""
    if not raw_path or "\x00" in raw_path or "\\" in raw_path:
        raise ValueError(f"Invalid bundle member path: {raw_path!r}")
    if raw_path.startswith("/") or re.match(r"^[A-Za-z]:", raw_path):
        raise ValueError(f"Absolute bundle member path forbidden: {raw_path!r}")
    pure = PurePosixPath(raw_path)
    if any(part in ("", ".", "..") for part in pure.parts):
        raise ValueError(f"Unsafe path traversal in bundle member: {raw_path!r}")
    normalized = pure.as_posix()
    if normalized == "manifest.json":
        return normalized
    if len(pure.parts) < 3 or pure.parts[0] != "vault" or pure.parts[1] not in _ALLOWED_VAULT_SUBDIRS:
        raise ValueError(f"Unexpected bundle path outside allowed vault/ subtree: {raw_path!r}")
    return normalized


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    unix_mode = (info.external_attr >> 16) & 0o170000
    return unix_mode == 0o120000


def _date_prefix(ts: str) -> str:
    return parse_utc_iso(ts).strftime("%Y-%m-%d")


def _month_prefix(ts: str) -> str:
    return parse_utc_iso(ts).strftime("%Y-%m")


def export_portable_bundle(
    cfg: AppConfig,
    output_path: str | Path,
    *,
    exclude_local_only: bool = True,
    bundle_format: Literal["auto", "zip", "dir"] = "auto",
    redact_content_paths: bool = False,
) -> ExportReport:
    """Export a cross-OS portable Vault bundle (`.zip` or directory) strictly read-only.

    When `exclude_local_only=True` (default), strips all `local_only=True` records across all
    four memory layers plus all cascading references in settlements, lifecycle, review_queue,
    and consolidation_runs, sanitizes host absolute paths in metadata/system fields, and scans
    for secrets. Set `redact_content_paths=True` to additionally redact embedded host paths
    inside memory titles/bodies/claims (recomputing `content_hash` for sanitized publication).
    """
    out = Path(output_path).resolve()
    _assert_safe_output_path(cfg, out)
    fmt = _resolve_export_format(out, bundle_format)
    exported_at = utc_now_iso()

    # Strictly read-only load of raw (pre-lifecycle) Vault state so lifecycle.jsonl replays identically.
    snap = load_vault_state(cfg, create_dirs=False, apply_lifecycle=False)
    report = ExportReport(
        output_path=str(out),
        bundle_format=fmt,
        exclude_local_only=exclude_local_only,
        redact_content_paths=redact_content_paths,
        exported_at=exported_at,
        warnings=list(snap.warnings),
    )

    private_ids: set[str] = set()
    if exclude_local_only:
        for eid, (ev, _, _) in snap.events.items():
            if ev.local_only:
                private_ids.add(eid)
        for wid, (wev, _) in snap.working_events.items():
            if wev.local_only:
                private_ids.add(wid)
        for fid, (fact, _) in snap.facts.items():
            if fact.local_only:
                private_ids.add(fid)
        for rid, (rule, _) in snap.procedural_rules.items():
            if rule.local_only:
                private_ids.add(rid)
        report.excluded_local_only_items = len(private_ids)

    files_data: dict[str, tuple[bytes, int]] = {}
    exported_event_ids: set[str] = set()
    exported_item_ids: set[str] = set()

    # 1. Partition events into episodic/ (settled) vs inbox/ (raw)
    episodic_by_month: dict[str, list[MemoryEvent]] = defaultdict(list)
    inbox_by_day: dict[str, list[MemoryEvent]] = defaultdict(list)
    for eid in sorted(snap.events.keys()):
        ev, ref, _status = snap.events[eid]
        if exclude_local_only and (ev.local_only or eid in private_ids):
            continue
        guard = scan_and_guard(f"{ev.title}\n{ev.content}", mode="block")
        if not guard.allowed:
            report.blocked_secret_records += 1
            report.warnings.append(f"Skipped event '{eid}' blocked by secret guard.")
            continue
        ev_updates: dict[str, Any] = {"metadata": _sanitize_mapping(ev.metadata)}
        if _contains_host_path(ev.title) or _contains_host_path(ev.content):
            report.content_host_paths_detected += 1
            if redact_content_paths:
                new_title = _sanitize_embedded_paths(ev.title)
                new_content = _sanitize_embedded_paths(ev.content)
                ev_updates["title"] = new_title
                ev_updates["content"] = new_content
                ev_updates["content_hash"] = compute_content_hash(new_content)
        clean_ev = ev.model_copy(update=ev_updates)
        is_episodic = ref.startswith("episodic/") or eid in snap.settlements
        if is_episodic:
            episodic_by_month[_month_prefix(clean_ev.created_at)].append(clean_ev)
        else:
            inbox_by_day[_date_prefix(clean_ev.created_at)].append(clean_ev)
        exported_event_ids.add(eid)
        exported_item_ids.add(eid)
        report.events_exported += 1

    exported_episodic_refs: dict[str, str] = {}
    for month in sorted(episodic_by_month.keys()):
        evs = sorted(episodic_by_month[month], key=lambda e: (e.created_at, e.id))
        rel = f"vault/episodic/{month}.jsonl"
        for line_no, ev in enumerate(evs, start=1):
            exported_episodic_refs[ev.id] = f"episodic/{month}.jsonl#L{line_no}"
        files_data[rel] = (_serialize_jsonl(evs), len(evs))

    for day in sorted(inbox_by_day.keys()):
        evs = sorted(inbox_by_day[day], key=lambda e: (e.created_at, e.id))
        rel = f"vault/inbox/{day}.jsonl"
        files_data[rel] = (_serialize_jsonl(evs), len(evs))

    # 2. Working drafts
    for wid in sorted(snap.working_events.keys()):
        wev, _ = snap.working_events[wid]
        if exclude_local_only and (wev.local_only or wid in private_ids):
            continue
        guard = scan_and_guard(f"{wev.title}\n{wev.content}", mode="block")
        if not guard.allowed:
            report.blocked_secret_records += 1
            report.warnings.append(f"Skipped working draft '{wid}' blocked by secret guard.")
            continue
        w_updates: dict[str, Any] = {"metadata": _sanitize_mapping(wev.metadata)}
        if _contains_host_path(wev.title) or _contains_host_path(wev.content):
            report.content_host_paths_detected += 1
            if redact_content_paths:
                new_title = _sanitize_embedded_paths(wev.title)
                new_content = _sanitize_embedded_paths(wev.content)
                w_updates["title"] = new_title
                w_updates["content"] = new_content
                w_updates["content_hash"] = compute_content_hash(new_content)
        clean_wev = wev.model_copy(update=w_updates)
        rel = f"vault/working/{clean_wev.id}.json"
        payload = (json.dumps(clean_wev.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        )
        files_data[rel] = (payload, 1)
        exported_item_ids.add(wid)
        report.working_exported += 1

    # 3. Semantic facts (strip any dangling references to excluded private_ids)
    exported_facts: list[SemanticFact] = []
    for fid in sorted(snap.facts.keys()):
        fact, _ = snap.facts[fid]
        if exclude_local_only and (fact.local_only or fid in private_ids):
            continue
        guard = scan_and_guard(f"{fact.title}\n{fact.claim}\n{fact.l0_summary}", mode="block")
        if not guard.allowed:
            report.blocked_secret_records += 1
            report.warnings.append(f"Skipped semantic fact '{fid}' blocked by secret guard.")
            continue
        fact_updates: dict[str, Any] = {}
        if exclude_local_only and private_ids:
            clean_sources = [sid for sid in fact.source_ids if sid not in private_ids]
            if not clean_sources:
                report.excluded_related_records += 1
                report.warnings.append(
                    f"Excluded semantic fact '{fid}' because all source_ids referenced local_only items."
                )
                continue
            fact_updates["source_ids"] = clean_sources
            fact_updates["supersedes_id"] = None if fact.supersedes_id in private_ids else fact.supersedes_id
            fact_updates["conflict_with_ids"] = [cid for cid in fact.conflict_with_ids if cid not in private_ids]
        if (
            _contains_host_path(fact.title)
            or _contains_host_path(fact.claim)
            or _contains_host_path(fact.l0_summary)
            or any(_contains_host_path(x) for x in fact.l1_outline)
        ):
            report.content_host_paths_detected += 1
            if redact_content_paths:
                new_title = _sanitize_embedded_paths(fact.title)
                new_claim = _sanitize_embedded_paths(fact.claim)
                fact_updates["title"] = new_title
                fact_updates["claim"] = new_claim
                fact_updates["l0_summary"] = _sanitize_embedded_paths(fact.l0_summary)
                fact_updates["l1_outline"] = [_sanitize_embedded_paths(x) for x in fact.l1_outline]
                fact_updates["content_hash"] = compute_content_hash(f"{new_title}\n{new_claim}")
        if fact_updates:
            fact = fact.model_copy(update=fact_updates)
        exported_facts.append(fact)
        exported_item_ids.add(fid)
    if exported_facts:
        exported_facts.sort(key=lambda f: (f.created_at, f.id))
        files_data["vault/semantic/facts.jsonl"] = (_serialize_jsonl(exported_facts), len(exported_facts))
        report.facts_exported = len(exported_facts)

    # 4. Procedural rules
    used_proc_slugs: set[str] = set()
    for rid in sorted(snap.procedural_rules.keys()):
        rule, _ = snap.procedural_rules[rid]
        if exclude_local_only and (rule.local_only or rid in private_ids):
            continue
        guard = scan_and_guard(f"{rule.title}\n{rule.content}", mode="block")
        if not guard.allowed:
            report.blocked_secret_records += 1
            report.warnings.append(f"Skipped procedural rule '{rid}' blocked by secret guard.")
            continue
        r_updates: dict[str, Any] = {}
        if exclude_local_only and private_ids:
            r_updates["source_ids"] = [sid for sid in rule.source_ids if sid not in private_ids]
        if _contains_host_path(rule.title) or _contains_host_path(rule.content):
            report.content_host_paths_detected += 1
            if redact_content_paths:
                new_title = _sanitize_embedded_paths(rule.title)
                new_content = _sanitize_embedded_paths(rule.content)
                r_updates["title"] = new_title
                r_updates["content"] = new_content
                r_updates["content_hash"] = compute_content_hash(f"{new_title}\n{new_content}")
        safe_slug = slugify(rule.slug, fallback="rule")
        if safe_slug in used_proc_slugs:
            safe_slug = f"{safe_slug}-{rule.id[-6:]}"
        used_proc_slugs.add(safe_slug)
        r_updates["slug"] = safe_slug
        rule = rule.model_copy(update=r_updates)
        files_data[f"vault/procedural/{safe_slug}.md"] = (_render_procedural_bytes(rule), 1)
        exported_item_ids.add(rid)
        report.procedural_exported += 1

    # 5. Settlements (keep only settlements pointing to exported events, with canonical bundle-relative refs)
    exported_settlements: list[SettlementRecord] = []
    for eid in sorted(snap.settlements.keys()):
        rec = snap.settlements[eid]
        if exclude_local_only and eid in private_ids:
            report.excluded_related_records += 1
            continue
        if eid not in exported_event_ids:
            report.excluded_related_records += 1
            continue
        clean_ref = exported_episodic_refs.get(eid) or _sanitize_embedded_paths(rec.episodic_ref)
        exported_settlements.append(rec.model_copy(update={"episodic_ref": clean_ref}))
    if exported_settlements:
        exported_settlements.sort(key=lambda s: (s.settled_at, s.id))
        files_data["vault/system/settlements.jsonl"] = (
            _serialize_jsonl(exported_settlements),
            len(exported_settlements),
        )
        report.settlements_exported = len(exported_settlements)

    # 6. Lifecycle events (preserve exact chronological order; sanitize embedded paths in reasons)
    exported_lifecycle: list[LifecycleEvent] = []
    for lev in snap.lifecycle_events:
        if exclude_local_only and lev.item_id in private_ids:
            report.excluded_related_records += 1
            continue
        if lev.item_id not in exported_item_ids:
            report.excluded_related_records += 1
            continue
        clean_reason = _sanitize_embedded_paths(lev.reason)
        if not scan_and_guard(clean_reason, mode="block").allowed:
            clean_reason = "<redacted>"
        exported_lifecycle.append(lev.model_copy(update={"reason": clean_reason}))
    if exported_lifecycle:
        files_data["vault/system/lifecycle.jsonl"] = (
            _serialize_jsonl(exported_lifecycle),
            len(exported_lifecycle),
        )
        report.lifecycle_exported = len(exported_lifecycle)

    # 7. Review queue entries (strip any entry touching private_ids or local_only proposals; sanitize paths)
    exported_reviews: list[ReviewQueueEntry] = []
    for rev_id in sorted(snap.review_queue.keys()):
        entry = snap.review_queue[rev_id]
        if exclude_local_only:
            if (
                bool(entry.proposed.get("local_only", False))
                or (entry.target_item_id and entry.target_item_id in private_ids)
                or any(eid in private_ids for eid in entry.evidence_ids)
            ):
                report.excluded_related_records += 1
                continue
        raw_check = json.dumps(entry.proposed, ensure_ascii=False) + "\n" + entry.reason
        if not scan_and_guard(raw_check, mode="block").allowed:
            report.blocked_secret_records += 1
            report.warnings.append(f"Skipped review entry '{rev_id}' blocked by secret guard.")
            continue
        clean_entry = entry.model_copy(
            update={
                "proposed": _sanitize_mapping(entry.proposed),
                "reason": _sanitize_embedded_paths(entry.reason),
                "decision_note": _sanitize_embedded_paths(entry.decision_note)
                if entry.decision_note
                else None,
            }
        )
        exported_reviews.append(clean_entry)
    if exported_reviews:
        exported_reviews.sort(key=lambda r: (r.created_at, r.id))
        files_data["vault/system/review_queue.jsonl"] = (
            _serialize_jsonl(exported_reviews),
            len(exported_reviews),
        )
        report.reviews_exported = len(exported_reviews)

    # 8. Consolidation runs (exclude runs referencing private_ids; sanitize embedded paths in errors)
    exported_runs: list[ConsolidationRun] = []
    for run_id in sorted(snap.consolidation_runs.keys()):
        run = snap.consolidation_runs[run_id]
        if exclude_local_only and any(eid in private_ids for eid in run.input_event_ids):
            report.excluded_related_records += 1
            continue
        clean_err = _sanitize_embedded_paths(run.error) if run.error else None
        if clean_err and not scan_and_guard(clean_err, mode="block").allowed:
            clean_err = "<redacted>"
        exported_runs.append(run.model_copy(update={"error": clean_err}))
    if exported_runs:
        exported_runs.sort(key=lambda r: (r.started_at, r.run_id))
        files_data["vault/system/consolidation_runs.jsonl"] = (
            _serialize_jsonl(exported_runs),
            len(exported_runs),
        )
        report.runs_exported = len(exported_runs)

    # 9. Build manifest.json with per-file SHA-256 checksums
    manifest_files: list[dict[str, Any]] = []
    total_bytes = 0
    for rel_path in sorted(files_data.keys()):
        raw_bytes, rec_cnt = files_data[rel_path]
        total_bytes += len(raw_bytes)
        manifest_files.append(
            {
                "path": rel_path,
                "sha256": _sha256_bytes(raw_bytes),
                "bytes": len(raw_bytes),
                "record_count": rec_cnt,
            }
        )

    manifest = {
        "bundle_format_version": BUNDLE_FORMAT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "exported_at": exported_at,
        "exclude_local_only": exclude_local_only,
        "redact_content_paths": redact_content_paths,
        "counts": {
            "events": report.events_exported,
            "working": report.working_exported,
            "settlements": report.settlements_exported,
            "facts": report.facts_exported,
            "procedural": report.procedural_exported,
            "lifecycle": report.lifecycle_exported,
            "reviews": report.reviews_exported,
            "runs": report.runs_exported,
            "excluded_local_only_items": report.excluded_local_only_items,
            "excluded_related_records": report.excluded_related_records,
        },
        "files": manifest_files,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    report.manifest_sha256 = _sha256_bytes(manifest_bytes)
    total_bytes += len(manifest_bytes)

    # 10. Persist bundle atomically
    if fmt == "zip":
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp_zip = out.with_suffix(out.suffix + ".tmp")
        try:
            with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("manifest.json", manifest_bytes)
                for rel_path in sorted(files_data.keys()):
                    zf.writestr(rel_path, files_data[rel_path][0])
            os.replace(tmp_zip, out)
        except Exception:
            if tmp_zip.exists():
                tmp_zip.unlink()
            raise
    else:
        if out.exists() and not out.is_dir():
            raise ValueError(f"Directory export target exists and is not a directory: {out}")
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_bytes(manifest_bytes)
        for rel_path in sorted(files_data.keys()):
            dest = out / PurePosixPath(rel_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(files_data[rel_path][0])

    report.files_written = len(manifest_files) + 1
    report.total_bytes = total_bytes
    return report


def _read_zip_member_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_member_bytes: int,
    remaining_total_bytes: int,
) -> bytes:
    """Stream-read a ZIP entry with hard per-file, compression-ratio, and total-byte caps."""
    if info.file_size > max_member_bytes:
        raise ValueError(
            f"Bundle member '{info.filename}' exceeds single-file quota ({info.file_size} > {max_member_bytes} bytes)."
        )
    if info.file_size > remaining_total_bytes:
        raise ValueError(
            f"Bundle exceeds total uncompressed size quota ({MAX_BUNDLE_TOTAL_BYTES} bytes)."
        )
    if (
        info.file_size > 1024 * 1024
        and info.compress_size > 0
        and (info.file_size / info.compress_size) > MAX_ZIP_COMPRESSION_RATIO
    ):
        raise ValueError(
            f"Bundle member '{info.filename}' rejected due to suspicious compression ratio "
            f"({info.file_size / info.compress_size:.1f}x > {MAX_ZIP_COMPRESSION_RATIO}x)."
        )

    cap = min(max_member_bytes, remaining_total_bytes)
    buf = bytearray()
    with zf.open(info, mode="r") as stream:
        while True:
            chunk = stream.read(_ZIP_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            if len(buf) + len(chunk) > cap:
                raise ValueError(
                    f"Bundle member '{info.filename}' exceeded uncompressed size quota ({cap} bytes) while streaming."
                )
            buf.extend(chunk)
    return bytes(buf)


def _read_bundle_files(
    input_path: Path,
    *,
    max_members: int = MAX_BUNDLE_MEMBERS,
    max_member_bytes: int = MAX_BUNDLE_MEMBER_BYTES,
    max_total_bytes: int = MAX_BUNDLE_TOTAL_BYTES,
) -> tuple[dict[str, Any], dict[str, bytes], str]:
    """Read and strictly validate a `.zip` or directory portable bundle (quotas + manifest + SHA-256 + anti-traversal)."""
    if not input_path.exists():
        raise FileNotFoundError(f"Portable bundle not found: {input_path}")

    raw_members: dict[str, bytes] = {}
    total_read = 0

    if input_path.is_file():
        if not zipfile.is_zipfile(input_path):
            raise ValueError(f"Unsupported bundle file (expected .zip archive or directory): {input_path}")
        with zipfile.ZipFile(input_path, mode="r") as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            if len(infos) > max_members:
                raise ValueError(
                    f"Bundle member count ({len(infos)}) exceeds quota ({max_members})."
                )
            for info in infos:
                if _is_zip_symlink(info):
                    raise ValueError(f"Symlink entries are forbidden in portable bundles: {info.filename!r}")
                norm = _validate_rel_posix_path(info.filename)
                if norm in raw_members:
                    raise ValueError(f"Duplicate entry '{norm}' in portable zip bundle.")
                blob = _read_zip_member_bounded(
                    zf,
                    info,
                    max_member_bytes=max_member_bytes,
                    remaining_total_bytes=max_total_bytes - total_read,
                )
                total_read += len(blob)
                raw_members[norm] = blob
    elif input_path.is_dir():
        member_count = 0
        for child in sorted(input_path.rglob("*")):
            if child.is_symlink():
                raise ValueError(f"Symlink entries are forbidden in portable bundles: {child}")
            if child.is_dir():
                continue
            member_count += 1
            if member_count > max_members:
                raise ValueError(
                    f"Bundle directory file count exceeds quota ({max_members})."
                )
            rel = child.relative_to(input_path).as_posix()
            norm = _validate_rel_posix_path(rel)
            size = child.stat().st_size
            if size > max_member_bytes:
                raise ValueError(
                    f"Bundle file '{norm}' exceeds single-file quota ({size} > {max_member_bytes} bytes)."
                )
            if total_read + size > max_total_bytes:
                raise ValueError(
                    f"Bundle exceeds total size quota ({max_total_bytes} bytes)."
                )
            blob = child.read_bytes()
            total_read += len(blob)
            raw_members[norm] = blob
    else:
        raise ValueError(f"Unsupported bundle path: {input_path}")

    if "manifest.json" not in raw_members:
        raise ValueError("Portable bundle is missing required 'manifest.json'.")
    manifest_bytes = raw_members["manifest.json"]
    manifest_sha256 = _sha256_bytes(manifest_bytes)
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Bundle manifest.json must be a JSON object.")

    fmt_ver = manifest.get("bundle_format_version")
    if not isinstance(fmt_ver, int) or isinstance(fmt_ver, bool) or fmt_ver < 1:
        raise ValueError(f"Invalid bundle_format_version in manifest: {fmt_ver!r}")
    if fmt_ver > BUNDLE_FORMAT_VERSION:
        raise ValueError(
            f"Bundle format version ({fmt_ver}) is newer than supported version ({BUNDLE_FORMAT_VERSION})."
        )

    schema_ver = manifest.get("schema_version")
    if not isinstance(schema_ver, int) or isinstance(schema_ver, bool) or schema_ver < 0:
        raise ValueError(f"Invalid schema_version in manifest: {schema_ver!r}")
    if schema_ver > SCHEMA_VERSION:
        raise SchemaVersionTooNewError(
            f"Bundle schema_version ({schema_ver}) is newer than supported version ({SCHEMA_VERSION})."
        )

    files_list = manifest.get("files")
    if not isinstance(files_list, list):
        raise ValueError("Bundle manifest.json missing 'files' list.")

    expected_paths: set[str] = set()
    verified_files: dict[str, bytes] = {}
    for entry in files_list:
        if not isinstance(entry, dict):
            raise ValueError("Invalid file entry in manifest.json.")
        rel_path = _validate_rel_posix_path(str(entry.get("path", "")))
        if rel_path == "manifest.json":
            raise ValueError("manifest.json must not list itself in 'files'.")
        if rel_path in expected_paths:
            raise ValueError(f"Duplicate path '{rel_path}' in manifest.json.")
        expected_paths.add(rel_path)

        if rel_path not in raw_members:
            raise ValueError(f"Bundle missing file declared in manifest: {rel_path}")
        blob = raw_members[rel_path]
        expected_bytes = entry.get("bytes")
        expected_sha = str(entry.get("sha256", "")).lower()
        if isinstance(expected_bytes, int) and len(blob) != expected_bytes:
            raise ValueError(
                f"Byte size mismatch for '{rel_path}': expected {expected_bytes}, got {len(blob)}"
            )
        actual_sha = _sha256_bytes(blob)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 checksum mismatch for '{rel_path}': expected {expected_sha}, got {actual_sha}"
            )
        verified_files[rel_path] = blob

    unexpected = set(raw_members.keys()) - expected_paths - {"manifest.json"}
    if unexpected:
        raise ValueError(
            f"Bundle contains undeclared file(s) not covered by manifest checksums: {sorted(unexpected)}"
        )

    return manifest, verified_files, manifest_sha256


def _parse_jsonl_bytes(
    blob: bytes,
    model_cls: type[BaseModel],
) -> list[Any]:
    out: list[Any] = []
    record_kind: RecordKind = model_cls.__name__  # type: ignore[assignment]
    for raw_line in blob.decode("utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        payload = json.loads(stripped)
        upgraded = upcast_record(record_kind, payload)
        out.append(model_cls.model_validate(upgraded))
    return out


def _event_matches(a: MemoryEvent, b: MemoryEvent) -> bool:
    return (
        a.content_hash == b.content_hash
        and a.layer == b.layer
        and a.title == b.title
        and a.scope == b.scope
        and a.local_only == b.local_only
        and a.pinned == b.pinned
    )


def _fact_matches(a: SemanticFact, b: SemanticFact) -> bool:
    return (
        a.content_hash == b.content_hash
        and a.status == b.status
        and a.scope == b.scope
        and a.valid_from == b.valid_from
        and a.valid_to == b.valid_to
        and a.pinned == b.pinned
        and a.local_only == b.local_only
        and a.supersedes_id == b.supersedes_id
    )


def _procedural_matches(a: ProceduralRule, b: ProceduralRule) -> bool:
    return (
        a.title == b.title
        and a.content_hash == b.content_hash
        and a.scope == b.scope
        and a.local_only == b.local_only
        and a.pinned == b.pinned
    )


def _pending_procedural_review_key(
    slug: str, content_hash: str, scope: str, local_only: bool, pinned: bool
) -> tuple[str, str, str, bool, bool]:
    return (slug, content_hash, scope, local_only, pinned)


def _is_sqlite_projection_stale(cfg: AppConfig, store: MemoryStore, expected_item_ids: set[str]) -> bool:
    """Detect Vault-written / DB-missing drift (e.g. crash between Vault commit and store.rebuild())."""
    if not expected_item_ids:
        return False
    if not cfg.paths.db_path.is_file():
        return True
    try:
        conn = store.connect_readonly()
        try:
            db_ids = {
                str(r["id"]) for r in conn.execute("SELECT id FROM items").fetchall()
            }
            return not expected_item_ids.issubset(db_ids)
        finally:
            conn.close()
    except Exception:
        return True


def import_portable_bundle(
    cfg: AppConfig,
    store: MemoryStore,
    input_path: str | Path,
    *,
    dry_run: bool = False,
) -> BundleImportReport:
    """Validate and idempotently import a portable Vault bundle into `cfg`.

    Invariants:
    - Enforces member/byte/ratio quotas, verifies manifest SHA-256 checksums, and blocks
      Zip Slip / symlinks / secrets before touching disk.
    - `dry_run=True` is strictly read-only (zero directories, files, locks, or DB writes).
    - Repeating the same import produces zero duplicate JSONL rows and zero duplicate review entries;
      if a prior run crashed after writing Vault SoT before SQLite rebuild, re-running detects the
      unprojected Vault items and automatically repairs the SQLite projection.
    - Never silently overwrites existing `procedural` rules with different content; routes conflicts
      into `review_queue` (`action_type="update_procedural"`).
    - Safely projects imported Vault records via `store.rebuild(preserve_vectors=True)` and queues
      new chunks for background embedding (respecting `local_only` isolation).
    """
    src = Path(input_path).resolve()
    manifest, verified_files, manifest_sha256 = _read_bundle_files(src)

    report = BundleImportReport(
        input_path=str(src),
        dry_run=dry_run,
        bundle_format_version=int(manifest["bundle_format_version"]),
        bundle_schema_version=int(manifest["schema_version"]),
        exclude_local_only_bundle=bool(manifest.get("exclude_local_only", True)),
        manifest_sha256=manifest_sha256,
    )

    # Parse and validate all records in memory first (fail fast before touching disk).
    bundle_episodic: list[MemoryEvent] = []
    bundle_inbox: list[MemoryEvent] = []
    bundle_working: list[MemoryEvent] = []
    bundle_facts: list[SemanticFact] = []
    bundle_procedural: list[ProceduralRule] = []
    bundle_settlements: list[SettlementRecord] = []
    bundle_lifecycle: list[LifecycleEvent] = []
    bundle_reviews: list[ReviewQueueEntry] = []
    bundle_runs: list[ConsolidationRun] = []

    for rel_path in sorted(verified_files.keys()):
        blob = verified_files[rel_path]
        pure = PurePosixPath(rel_path)
        subdir = pure.parts[1]
        name = pure.name

        if subdir == "episodic" and name.endswith(".jsonl"):
            for ev in _parse_jsonl_bytes(blob, MemoryEvent):
                assert_safe_for_vault(f"{ev.title}\n{ev.content}")
                bundle_episodic.append(ev)
        elif subdir == "inbox" and name.endswith(".jsonl"):
            for ev in _parse_jsonl_bytes(blob, MemoryEvent):
                assert_safe_for_vault(f"{ev.title}\n{ev.content}")
                bundle_inbox.append(ev)
        elif subdir == "working" and name.endswith(".json"):
            payload = json.loads(blob.decode("utf-8"))
            upgraded = upcast_record("MemoryEvent", payload)
            wev = MemoryEvent.model_validate(upgraded)
            assert_safe_for_vault(f"{wev.title}\n{wev.content}")
            bundle_working.append(wev)
        elif subdir == "semantic" and name == "facts.jsonl":
            for fact in _parse_jsonl_bytes(blob, SemanticFact):
                assert_safe_for_vault(f"{fact.title}\n{fact.claim}\n{fact.l0_summary}")
                bundle_facts.append(fact)
        elif subdir == "procedural" and name.endswith(".md"):
            rule = parse_procedural_markdown_text(
                blob.decode("utf-8"),
                default_slug=pure.stem,
                source_label=rel_path,
            )
            assert_safe_for_vault(f"{rule.title}\n{rule.content}")
            bundle_procedural.append(rule)
        elif subdir == "system" and name == "settlements.jsonl":
            bundle_settlements.extend(_parse_jsonl_bytes(blob, SettlementRecord))
        elif subdir == "system" and name == "lifecycle.jsonl":
            bundle_lifecycle.extend(_parse_jsonl_bytes(blob, LifecycleEvent))
        elif subdir == "system" and name == "review_queue.jsonl":
            for entry in _parse_jsonl_bytes(blob, ReviewQueueEntry):
                raw_check = json.dumps(entry.proposed, ensure_ascii=False) + "\n" + entry.reason
                assert_safe_for_vault(raw_check)
                bundle_reviews.append(entry)
        elif subdir == "system" and name == "consolidation_runs.jsonl":
            bundle_runs.extend(_parse_jsonl_bytes(blob, ConsolidationRun))

    def _plan_diff(target_snap: Any) -> dict[str, Any]:
        to_add_episodic: list[MemoryEvent] = []
        to_add_inbox: list[MemoryEvent] = []
        to_add_working: list[MemoryEvent] = []
        to_add_facts: list[SemanticFact] = []
        to_add_procedural: list[ProceduralRule] = []
        to_route_proc_reviews: list[ReviewQueueEntry] = []
        to_add_settlements: list[SettlementRecord] = []
        to_add_lifecycle: list[LifecycleEvent] = []
        to_add_reviews: list[ReviewQueueEntry] = []
        to_add_runs: list[ConsolidationRun] = []

        skipped = 0
        conflicts: list[dict[str, Any]] = []

        seen_ev_ids: set[str] = set()
        planned_event_ids: set[str] = set()
        for ev, bucket in [
            *((e, "episodic") for e in bundle_episodic),
            *((e, "inbox") for e in bundle_inbox),
        ]:
            if ev.id in seen_ev_ids:
                continue
            seen_ev_ids.add(ev.id)
            if ev.id in target_snap.events:
                existing_ev = target_snap.events[ev.id][0]
                if _event_matches(existing_ev, ev):
                    skipped += 1
                else:
                    conflicts.append(
                        {
                            "kind": "MemoryEvent",
                            "id": ev.id,
                            "reason": "Existing event with same ID has different content/metadata; kept target record.",
                        }
                    )
                continue
            planned_event_ids.add(ev.id)
            if bucket == "episodic":
                to_add_episodic.append(ev)
            else:
                to_add_inbox.append(ev)

        for wev in bundle_working:
            if wev.id in target_snap.working_events:
                if _event_matches(target_snap.working_events[wev.id][0], wev):
                    skipped += 1
                else:
                    conflicts.append(
                        {
                            "kind": "WorkingDraft",
                            "id": wev.id,
                            "reason": "Existing working draft with same ID differs; kept target record.",
                        }
                    )
                continue
            if wev.id in target_snap.events or wev.id in seen_ev_ids:
                skipped += 1
                continue
            to_add_working.append(wev)

        for fact in bundle_facts:
            if fact.id in target_snap.facts:
                if _fact_matches(target_snap.facts[fact.id][0], fact):
                    skipped += 1
                else:
                    conflicts.append(
                        {
                            "kind": "SemanticFact",
                            "id": fact.id,
                            "reason": "Existing semantic fact with same ID differs; kept target record.",
                        }
                    )
                continue
            to_add_facts.append(fact)

        # Build target procedural lookup by slug and by ID, plus existing pending review dedupe set.
        target_proc_by_slug: dict[str, ProceduralRule] = {}
        for existing_rule, _ in target_snap.procedural_rules.values():
            target_proc_by_slug[slugify(existing_rule.slug, fallback="rule")] = existing_rule

        existing_pending_proc_keys: set[tuple[str, str, str, bool, bool]] = set()
        for rev in target_snap.review_queue.values():
            if rev.status == "pending" and rev.action_type == "update_procedural":
                p = rev.proposed
                p_slug = slugify(str(p.get("slug") or ""), fallback="rule")
                p_title = str(p.get("title") or p_slug)
                p_content = str(p.get("content") or "")
                p_hash = compute_content_hash(f"{p_title}\n{p_content}")
                p_scope = str(p.get("scope") or "global")
                existing_pending_proc_keys.add(
                    _pending_procedural_review_key(
                        p_slug,
                        p_hash,
                        p_scope,
                        bool(p.get("local_only", False)),
                        bool(p.get("pinned", False)),
                    )
                )

        # Track BOTH slug and ID within the bundle to prevent dual-writing conflicting intra-bundle rules.
        planned_proc_by_slug: dict[str, ProceduralRule] = {}
        planned_proc_by_id: dict[str, ProceduralRule] = {}
        for rule in bundle_procedural:
            safe_slug = slugify(rule.slug, fallback="rule")
            rule = rule.model_copy(update={"slug": safe_slug})

            # Intra-bundle duplicate ID or duplicate slug collision check.
            intra_conflict = planned_proc_by_id.get(rule.id) or planned_proc_by_slug.get(safe_slug)
            if intra_conflict is not None:
                if _procedural_matches(intra_conflict, rule) and intra_conflict.slug == safe_slug:
                    skipped += 1
                else:
                    conflicts.append(
                        {
                            "kind": "ProceduralRule",
                            "id": rule.id,
                            "slug": safe_slug,
                            "reason": (
                                f"Intra-bundle procedural conflict on id='{rule.id}' / slug='{safe_slug}'; "
                                "kept first planned rule and skipped conflicting duplicate."
                            ),
                        }
                    )
                continue

            existing_rule = target_proc_by_slug.get(safe_slug) or (
                target_snap.procedural_rules[rule.id][0]
                if rule.id in target_snap.procedural_rules
                else None
            )
            if existing_rule is None:
                to_add_procedural.append(rule)
                planned_proc_by_slug[safe_slug] = rule
                planned_proc_by_id[rule.id] = rule
                continue
            if _procedural_matches(existing_rule, rule):
                skipped += 1
                continue

            # Never silently overwrite an existing procedural rule: route into review_queue (idempotently).
            dedupe_key = _pending_procedural_review_key(
                safe_slug, rule.content_hash, rule.scope, rule.local_only, rule.pinned
            )
            if dedupe_key in existing_pending_proc_keys:
                skipped += 1
                continue
            existing_pending_proc_keys.add(dedupe_key)
            to_route_proc_reviews.append(
                ReviewQueueEntry(
                    action_type="update_procedural",
                    target_item_id=existing_rule.id,
                    proposed={
                        "slug": safe_slug,
                        "title": rule.title,
                        "content": rule.content,
                        "tags": rule.tags,
                        "local_only": rule.local_only,
                        "pinned": rule.pinned,
                        "scope": rule.scope,
                    },
                    evidence_ids=list(rule.source_ids),
                    reason=f"Portable import detected conflicting procedural rule '{safe_slug}'; queued for review.",
                )
            )

        known_event_ids = set(target_snap.events.keys()) | planned_event_ids
        seen_settlement_events: set[str] = set()
        for rec in bundle_settlements:
            if rec.event_id in target_snap.settlements or rec.event_id in seen_settlement_events:
                skipped += 1
                continue
            if rec.event_id not in known_event_ids:
                conflicts.append(
                    {
                        "kind": "SettlementRecord",
                        "id": rec.id,
                        "event_id": rec.event_id,
                        "reason": "Settlement references missing event_id not present in bundle or target vault; skipped.",
                    }
                )
                continue
            seen_settlement_events.add(rec.event_id)
            to_add_settlements.append(rec)

        existing_lifecycle_ids = {lev.id for lev in target_snap.lifecycle_events}
        for lev in bundle_lifecycle:
            if lev.id in existing_lifecycle_ids:
                skipped += 1
                continue
            existing_lifecycle_ids.add(lev.id)
            to_add_lifecycle.append(lev)

        for entry in bundle_reviews:
            if entry.id in target_snap.review_queue:
                skipped += 1
                continue
            to_add_reviews.append(entry)

        for run in bundle_runs:
            if run.run_id in target_snap.consolidation_runs:
                skipped += 1
                continue
            to_add_runs.append(run)

        return {
            "episodic": to_add_episodic,
            "inbox": to_add_inbox,
            "working": to_add_working,
            "facts": to_add_facts,
            "procedural": to_add_procedural,
            "proc_reviews": to_route_proc_reviews,
            "settlements": to_add_settlements,
            "lifecycle": to_add_lifecycle,
            "reviews": to_add_reviews,
            "runs": to_add_runs,
            "skipped": skipped,
            "conflicts": conflicts,
        }

    if dry_run:
        target_snap = load_vault_state(cfg, create_dirs=False, apply_lifecycle=False)
        plan = _plan_diff(target_snap)
        report.events_imported = len(plan["episodic"]) + len(plan["inbox"])
        report.working_imported = len(plan["working"])
        report.settlements_imported = len(plan["settlements"])
        report.facts_imported = len(plan["facts"])
        report.procedural_imported = len(plan["procedural"])
        report.procedural_routed_to_review = len(plan["proc_reviews"])
        report.lifecycle_imported = len(plan["lifecycle"])
        report.reviews_imported = len(plan["reviews"])
        report.runs_imported = len(plan["runs"])
        report.skipped_existing = plan["skipped"]
        report.conflicts = plan["conflicts"]
        return report

    # Real import: acquire vault_lock, re-compute diff under lock, write Vault SoT, commit Git,
    # then release vault_lock before calling store.rebuild(preserve_vectors=True) to honor lock order.
    wrote_anything = False
    expected_vault_item_ids: set[str] = set()
    with acquire_vault_lock(cfg.paths.locks_dir):
        target_snap = load_vault_state(cfg, create_dirs=True, apply_lifecycle=False)
        plan = _plan_diff(target_snap)

        episodic_refs: dict[str, str] = {}
        for ev in plan["episodic"]:
            episodic_refs[ev.id] = append_episodic_archive(cfg, ev)
        for ev in plan["inbox"]:
            append_inbox_event(cfg, ev)
        for wev in plan["working"]:
            append_inbox_event(cfg, wev)

        touched_topics: set[str] = set()
        for fact in plan["facts"]:
            append_semantic_fact(cfg, fact)
            touched_topics.add(fact.topic_slug)

        for rule in plan["procedural"]:
            write_procedural_rule(cfg, rule)

        for rev in plan["proc_reviews"]:
            append_review_entry(cfg, rev)

        # Resolve every new settlement's episodic_ref strictly against TARGET vault paths/line numbers.
        for rec in plan["settlements"]:
            target_ref = episodic_refs.get(rec.event_id)
            if target_ref is None and rec.event_id in target_snap.events:
                existing_ev, existing_ref, _ = target_snap.events[rec.event_id]
                if existing_ref.startswith("episodic/"):
                    target_ref = existing_ref
                else:
                    target_ref = append_episodic_archive(cfg, existing_ev)
                    episodic_refs[rec.event_id] = target_ref
            if target_ref is None:
                plan["conflicts"].append(
                    {
                        "kind": "SettlementRecord",
                        "id": rec.id,
                        "event_id": rec.event_id,
                        "reason": "Could not resolve target episodic_ref; skipped settlement.",
                    }
                )
                continue
            append_settlement(cfg, rec.model_copy(update={"episodic_ref": target_ref}))

        for lev in plan["lifecycle"]:
            append_lifecycle_event(cfg, lev)

        for entry in plan["reviews"]:
            append_review_entry(cfg, entry)

        for run in plan["runs"]:
            append_consolidation_run(cfg, run)

        total_new = (
            len(plan["episodic"])
            + len(plan["inbox"])
            + len(plan["working"])
            + len(plan["facts"])
            + len(plan["procedural"])
            + len(plan["proc_reviews"])
            + len(plan["settlements"])
            + len(plan["lifecycle"])
            + len(plan["reviews"])
            + len(plan["runs"])
        )
        wrote_anything = total_new > 0

        if touched_topics:
            refreshed = load_vault_state(cfg, create_dirs=True, apply_lifecycle=True)
            for topic in sorted(touched_topics):
                topic_facts = [f for f, _ in refreshed.facts.values() if f.topic_slug == topic]
                if topic_facts:
                    render_topic_markdown(cfg, topic, topic_facts)

        if wrote_anything:
            snapshot_vault(
                cfg,
                f"feat(vault): portable import ({len(plan['episodic']) + len(plan['inbox'])} events, "
                f"{len(plan['facts'])} facts, {len(plan['procedural'])} procedural)",
            )

        expected_vault_item_ids = (
            set(target_snap.events.keys())
            | {e.id for e in plan["episodic"]}
            | {e.id for e in plan["inbox"]}
            | set(target_snap.working_events.keys())
            | {w.id for w in plan["working"]}
            | set(target_snap.facts.keys())
            | {f.id for f in plan["facts"]}
            | set(target_snap.procedural_rules.keys())
            | {r.id for r in plan["procedural"]}
        )

        report.events_imported = len(plan["episodic"]) + len(plan["inbox"])
        report.working_imported = len(plan["working"])
        report.settlements_imported = len(plan["settlements"])
        report.facts_imported = len(plan["facts"])
        report.procedural_imported = len(plan["procedural"])
        report.procedural_routed_to_review = len(plan["proc_reviews"])
        report.lifecycle_imported = len(plan["lifecycle"])
        report.reviews_imported = len(plan["reviews"])
        report.runs_imported = len(plan["runs"])
        report.skipped_existing = plan["skipped"]
        report.conflicts = plan["conflicts"]

    # Always rebuild if new records were written OR if DB projection lags behind Vault (crash recovery).
    stale_projection = (not wrote_anything) and _is_sqlite_projection_stale(
        cfg, store, expected_vault_item_ids
    )
    if wrote_anything or stale_projection:
        reb = store.rebuild(preserve_vectors=True)
        report.projection_repaired = stale_projection
        report.rebuild_items_indexed = reb.items_indexed
        report.rebuild_vectors_reused = reb.vectors_reused
        report.rebuild_pending_queued = reb.pending_queued
        report.warnings.extend(reb.warnings)

    return report
