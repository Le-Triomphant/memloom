"""Vault source-of-truth I/O: append-only JSONL ledgers, Markdown projections, and deterministic replay."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ValidationError

from agent_memory.config import AppConfig, ensure_directories
from agent_memory.migrations import RecordKind, SchemaVersionTooNewError, upcast_record
from agent_memory.schema import (
    ConsolidationRun,
    LifecycleEvent,
    MemoryEvent,
    ProceduralRule,
    ReviewQueueEntry,
    SemanticFact,
    SettlementRecord,
    compute_content_hash,
    parse_utc_iso,
)
from agent_memory.security import assert_safe_for_vault

ModelT = TypeVar("ModelT", bound=BaseModel)

_SLUG_UNSAFE_RE = re.compile(r"[^\w\u4e00-\u9fff\-]+", re.UNICODE)


def slugify(text: str, fallback: str = "general") -> str:
    """Create a filesystem-safe, readable slug preserving ASCII and CJK characters."""
    cleaned = _SLUG_UNSAFE_RE.sub("-", text.strip().lower()).strip("-_")
    return cleaned[:64] if cleaned else fallback


def append_jsonl_model(path: Path, model: BaseModel) -> int:
    """Atomically append a single JSONL line with flush + fsync. Returns 1-based line number.

    Caller MUST hold vault lock.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(model.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":")) + "\n"
    encoded = line.encode("utf-8")

    # Determine existing line count safely for source_ref line anchoring.
    existing_lines = 0
    if path.is_file():
        with path.open("rb") as rfh:
            data = rfh.read()
            if data:
                existing_lines = data.count(b"\n")
                # If a previous crash left a partial line without trailing newline, pad a newline first
                # so the new record starts cleanly on its own line.
                if not data.endswith(b"\n"):
                    existing_lines += 1
                    encoded = b"\n" + encoded

    with path.open("ab") as afh:
        afh.write(encoded)
        afh.flush()
        os.fsync(afh.fileno())
    return existing_lines + 1


def read_jsonl_models(
    path: Path,
    model_cls: type[ModelT],
    warnings_out: list[str] | None = None,
) -> list[tuple[int, ModelT]]:
    """Read JSONL records tolerating truncated/corrupted final lines after crashes."""
    if not path.is_file():
        return []
    raw_bytes = path.read_bytes()
    if not raw_bytes:
        return []
    lines = raw_bytes.splitlines(keepends=True)
    results: list[tuple[int, ModelT]] = []
    total = len(lines)
    for idx, raw_line in enumerate(lines, start=1):
        text_line = raw_line.decode("utf-8", errors="replace").strip()
        if not text_line:
            continue
        is_last = idx == total
        try:
            payload = json.loads(text_line)
            record_kind: RecordKind = model_cls.__name__  # type: ignore[assignment]
            upgraded = upcast_record(record_kind, payload)
            results.append((idx, model_cls.model_validate(upgraded)))
        except (
            json.JSONDecodeError,
            ValidationError,
            ValueError,
            LookupError,
            SchemaVersionTooNewError,
        ) as exc:
            msg = f"Skipped malformed JSONL line {path.name}:{idx} ({'tail' if is_last else 'mid'}): {exc}"
            if warnings_out is not None:
                warnings_out.append(msg)
    return results


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _date_prefix(ts: str) -> str:
    return parse_utc_iso(ts).strftime("%Y-%m-%d")


def _month_prefix(ts: str) -> str:
    return parse_utc_iso(ts).strftime("%Y-%m")


def append_inbox_event(cfg: AppConfig, event: MemoryEvent) -> str:
    """Validate secret safety and append raw event to vault/inbox/YYYY-MM-DD.jsonl (or working/).

    Caller MUST hold vault lock. Returns vault-relative source_ref.
    """
    ensure_directories(cfg)
    assert_safe_for_vault(f"{event.title}\n{event.content}")

    if event.layer == "working":
        rel = Path("working") / f"{event.id}.json"
        _atomic_write_text(
            cfg.paths.vault_dir / rel,
            json.dumps(event.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        )
        return rel.as_posix()

    day = _date_prefix(event.created_at)
    target = cfg.paths.inbox_dir / f"{day}.jsonl"
    line_no = append_jsonl_model(target, event)
    return f"inbox/{day}.jsonl#L{line_no}"


def append_episodic_archive(cfg: AppConfig, event: MemoryEvent) -> str:
    """Idempotently archive an event into vault/episodic/YYYY-MM.jsonl. Caller MUST hold vault lock."""
    ensure_directories(cfg)
    month = _month_prefix(event.created_at)
    target = cfg.paths.episodic_dir / f"{month}.jsonl"

    # Idempotency check: skip duplicate event.id already present in that monthly file.
    for line_no, existing in read_jsonl_models(target, MemoryEvent):
        if existing.id == event.id:
            return f"episodic/{month}.jsonl#L{line_no}"

    line_no = append_jsonl_model(target, event)
    return f"episodic/{month}.jsonl#L{line_no}"


def append_settlement(cfg: AppConfig, record: SettlementRecord) -> str:
    """Append settlement marker to vault/system/settlements.jsonl. Caller MUST hold vault lock."""
    ensure_directories(cfg)
    target = cfg.paths.system_dir / "settlements.jsonl"
    line_no = append_jsonl_model(target, record)
    return f"system/settlements.jsonl#L{line_no}"


def append_semantic_fact(cfg: AppConfig, fact: SemanticFact) -> str:
    """Validate and append a canonical SemanticFact to vault/semantic/facts.jsonl. Caller MUST hold vault lock."""
    ensure_directories(cfg)
    assert_safe_for_vault(f"{fact.title}\n{fact.claim}\n{fact.l0_summary}")
    target = cfg.paths.semantic_dir / "facts.jsonl"
    line_no = append_jsonl_model(target, fact)
    return f"semantic/facts.jsonl#L{line_no}"


def append_consolidation_run(cfg: AppConfig, run: ConsolidationRun) -> str:
    """Persist durable consolidation run record in vault/system/consolidation_runs.jsonl."""
    ensure_directories(cfg)
    target = cfg.paths.system_dir / "consolidation_runs.jsonl"
    line_no = append_jsonl_model(target, run)
    return f"system/consolidation_runs.jsonl#L{line_no}"


def append_review_entry(cfg: AppConfig, entry: ReviewQueueEntry) -> str:
    """Persist durable review queue entry/state transition in vault/system/review_queue.jsonl."""
    ensure_directories(cfg)
    target = cfg.paths.system_dir / "review_queue.jsonl"
    line_no = append_jsonl_model(target, entry)
    return f"system/review_queue.jsonl#L{line_no}"


def append_lifecycle_event(cfg: AppConfig, event: LifecycleEvent) -> str:
    """Persist append-only pin/unpin/archive/unarchive transition in vault/system/lifecycle.jsonl.

    Caller MUST hold vault lock.
    """
    ensure_directories(cfg)
    target = cfg.paths.system_dir / "lifecycle.jsonl"
    line_no = append_jsonl_model(target, event)
    return f"system/lifecycle.jsonl#L{line_no}"


def write_procedural_rule(cfg: AppConfig, rule: ProceduralRule) -> str:
    """Write a protected procedural rule Markdown file with YAML frontmatter. Caller MUST hold vault lock."""
    ensure_directories(cfg)
    assert_safe_for_vault(f"{rule.title}\n{rule.content}")
    safe_slug = slugify(rule.slug, fallback="rule")
    rule = rule.model_copy(update={"slug": safe_slug})
    target = cfg.paths.procedural_dir / f"{safe_slug}.md"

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
    _atomic_write_text(target, body)
    return f"procedural/{safe_slug}.md"


def parse_procedural_markdown_text(
    raw: str,
    *,
    default_slug: str,
    source_label: str = "<memory>",
) -> ProceduralRule:
    """Parse procedural rule Markdown text with YAML frontmatter into an upcast ProceduralRule."""
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.startswith("---\n"):
        raise ValueError(f"Procedural file missing YAML frontmatter: {source_label}")
    end_idx = normalized.find("\n---\n", 4)
    if end_idx == -1:
        raise ValueError(f"Procedural file has unterminated YAML frontmatter: {source_label}")
    fm_text = normalized[4:end_idx]
    body = normalized[end_idx + 5 :].strip()
    meta = yaml.safe_load(fm_text)
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        raise ValueError(f"Procedural file YAML frontmatter must be a mapping: {source_label}")

    raw_payload: dict[str, Any] = dict(meta)
    # Only convert YAML-parsed datetime/date objects on timestamp fields; never coerce ints/bools to str.
    for ts_key in ("created_at", "updated_at"):
        ts_val = raw_payload.get(ts_key)
        if isinstance(ts_val, datetime):
            dt_utc = ts_val.astimezone(timezone.utc) if ts_val.tzinfo else ts_val.replace(tzinfo=timezone.utc)
            raw_payload[ts_key] = dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        elif isinstance(ts_val, date):
            raw_payload[ts_key] = f"{ts_val.isoformat()}T00:00:00.000000Z"

    raw_payload.setdefault("slug", default_slug)
    raw_payload.setdefault("title", default_slug)
    title_val = raw_payload["title"]
    if isinstance(title_val, str):
        heading = f"# {title_val}"
        if body.startswith(heading):
            body = body[len(heading) :].strip()
    raw_payload["content"] = body
    if "content_hash" not in raw_payload and isinstance(title_val, str):
        raw_payload["content_hash"] = compute_content_hash(f"{title_val}\n{body}")

    upgraded = upcast_record("ProceduralRule", raw_payload)
    return ProceduralRule.model_validate(upgraded)


def parse_procedural_markdown(path: Path) -> ProceduralRule:
    """Parse a vault/procedural/<slug>.md file back into a ProceduralRule model."""
    return parse_procedural_markdown_text(
        path.read_text(encoding="utf-8"),
        default_slug=path.stem,
        source_label=str(path),
    )


def render_topic_markdown(cfg: AppConfig, topic_slug: str, facts: list[SemanticFact]) -> str:
    """Deterministically render vault/topics/<slug>.md from canonical SemanticFacts."""
    ensure_directories(cfg)
    safe_slug = slugify(topic_slug, fallback="general")
    target = cfg.paths.topics_dir / f"{safe_slug}.md"
    ordered = sorted(facts, key=lambda f: (f.created_at, f.id))
    all_tags = sorted({tag for f in ordered for tag in f.tags})
    active_facts = [f for f in ordered if f.status not in {"superseded", "archived"}]
    archived_facts = [f for f in ordered if f.status == "archived"]
    superseded_facts = [f for f in ordered if f.status == "superseded"]

    frontmatter = {
        "topic_slug": safe_slug,
        "fact_ids": [f.id for f in ordered],
        "active_count": len(active_facts),
        "tags": all_tags,
        "updated_at": max((f.updated_at for f in ordered), default=""),
    }
    yaml_block = yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()

    lines: list[str] = [f"---\n{yaml_block}\n---", "", f"# Topic: {safe_slug}", ""]
    for fact in active_facts:
        badge = " [CONFLICTED]" if fact.status == "conflicted" else ""
        lines.append(f"## {fact.title}{badge} (`{fact.id}`)")
        lines.append("")
        lines.append(f"- **L0**: {fact.l0_summary}")
        if fact.l1_outline:
            lines.append("- **L1**:")
            for bullet in fact.l1_outline:
                lines.append(f"  - {bullet}")
        lines.append(f"- **Sources**: {', '.join(fact.source_ids)}")
        if fact.scope != "global":
            lines.append(f"- **Scope**: `{fact.scope}`")
        if fact.valid_from or fact.valid_to:
            lines.append(
                f"- **Validity**: {fact.valid_from or '*'} .. {fact.valid_to or '*'}"
            )
        if fact.supersedes_id:
            lines.append(f"- **Supersedes**: `{fact.supersedes_id}`")
        if fact.conflict_with_ids:
            lines.append(f"- **Conflicts With**: {', '.join(fact.conflict_with_ids)}")
        lines.append(f"- **Updated**: {fact.updated_at}")
        lines.append("")
        lines.append(fact.claim.strip())
        lines.append("")

    if archived_facts:
        lines.append("## Archived (Cold Zone)")
        lines.append("")
        for fact in archived_facts:
            lines.append(f"- `{fact.id}` ({fact.updated_at}): {fact.l0_summary}")
        lines.append("")

    if superseded_facts:
        lines.append("## Superseded History")
        lines.append("")
        for fact in superseded_facts:
            lines.append(f"- `{fact.id}` ({fact.updated_at}): {fact.l0_summary}")
        lines.append("")

    _atomic_write_text(target, "\n".join(lines).rstrip() + "\n")
    return f"topics/{safe_slug}.md"


def clear_working_drafts(cfg: AppConfig, draft_ids: set[str] | None = None) -> int:
    """Delete specific snapshotted working drafts after a verified consolidation commit.

    Caller MUST hold vault lock. If `draft_ids` is provided, ONLY those IDs are deleted so
    drafts created concurrently during an LLM call are never lost.
    """
    removed = 0
    if not cfg.paths.working_dir.is_dir():
        return 0
    if draft_ids is not None and not draft_ids:
        return 0
    for child in cfg.paths.working_dir.iterdir():
        if child.is_file() and child.suffix in {".json", ".md", ".txt"}:
            if draft_ids is not None and child.stem not in draft_ids:
                continue
            child.unlink()
            removed += 1
    return removed


@dataclass
class VaultSnapshot:
    """Complete deterministic state replayed solely from vault/ source-of-truth files."""

    events: dict[str, tuple[MemoryEvent, str, str]] = field(default_factory=dict)
    # event_id -> (event, source_ref, status['raw'|'consolidated'|'archived'])
    working_events: dict[str, tuple[MemoryEvent, str]] = field(default_factory=dict)
    settlements: dict[str, SettlementRecord] = field(default_factory=dict)
    facts: dict[str, tuple[SemanticFact, str]] = field(default_factory=dict)
    procedural_rules: dict[str, tuple[ProceduralRule, str]] = field(default_factory=dict)
    consolidation_runs: dict[str, ConsolidationRun] = field(default_factory=dict)
    review_queue: dict[str, ReviewQueueEntry] = field(default_factory=dict)
    lifecycle_events: list[LifecycleEvent] = field(default_factory=list)
    archived_at_by_id: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def load_vault_state(
    cfg: AppConfig,
    *,
    create_dirs: bool = True,
    apply_lifecycle: bool = True,
) -> VaultSnapshot:
    """Deterministically replay the entire vault/ directory into an in-memory snapshot."""
    if create_dirs:
        ensure_directories(cfg)
    snap = VaultSnapshot()

    # 1. Settlements (event_id -> SettlementRecord)
    settlements_path = cfg.paths.system_dir / "settlements.jsonl"
    for _, rec in read_jsonl_models(settlements_path, SettlementRecord, snap.warnings):
        snap.settlements[rec.event_id] = rec

    # 2. Episodic archive first (canonical consolidated episodic copy)
    if cfg.paths.episodic_dir.is_dir():
        for path in sorted(cfg.paths.episodic_dir.glob("*.jsonl")):
            for line_no, ev in read_jsonl_models(path, MemoryEvent, snap.warnings):
                ref = f"episodic/{path.name}#L{line_no}"
                snap.events[ev.id] = (ev, ref, "consolidated")

    # 3. Inbox events (deduplicated against episodic by event.id; unsettled remain raw)
    if cfg.paths.inbox_dir.is_dir():
        for path in sorted(cfg.paths.inbox_dir.glob("*.jsonl")):
            for line_no, ev in read_jsonl_models(path, MemoryEvent, snap.warnings):
                if ev.id in snap.events:
                    continue
                ref = f"inbox/{path.name}#L{line_no}"
                if ev.id in snap.settlements:
                    snap.events[ev.id] = (ev, snap.settlements[ev.id].episodic_ref, "consolidated")
                else:
                    snap.events[ev.id] = (ev, ref, "raw")

    # 4. Working drafts
    if cfg.paths.working_dir.is_dir():
        for path in sorted(cfg.paths.working_dir.glob("*.json")):
            try:
                raw_payload = json.loads(path.read_text(encoding="utf-8"))
                upgraded = upcast_record("MemoryEvent", raw_payload)
                ev = MemoryEvent.model_validate(upgraded)
                snap.working_events[ev.id] = (ev, f"working/{path.name}")
            except (
                json.JSONDecodeError,
                ValueError,
                ValidationError,
                LookupError,
                SchemaVersionTooNewError,
            ) as exc:
                snap.warnings.append(f"Skipped invalid working draft {path.name}: {exc}")

    # 5. Semantic facts ledger (latest record per fact.id wins)
    facts_path = cfg.paths.semantic_dir / "facts.jsonl"
    for line_no, fact in read_jsonl_models(facts_path, SemanticFact, snap.warnings):
        snap.facts[fact.id] = (fact, f"semantic/facts.jsonl#L{line_no}")

    # 6. Procedural rules
    if cfg.paths.procedural_dir.is_dir():
        for path in sorted(cfg.paths.procedural_dir.glob("*.md")):
            try:
                rule = parse_procedural_markdown(path)
                snap.procedural_rules[rule.id] = (rule, f"procedural/{path.name}")
            except Exception as exc:
                snap.warnings.append(f"Skipped invalid procedural rule {path.name}: {exc}")

    # 7. Consolidation runs (latest status per run_id wins)
    runs_path = cfg.paths.system_dir / "consolidation_runs.jsonl"
    for _, run in read_jsonl_models(runs_path, ConsolidationRun, snap.warnings):
        snap.consolidation_runs[run.run_id] = run

    # 8. Review queue (latest status per review id wins)
    review_path = cfg.paths.system_dir / "review_queue.jsonl"
    for _, entry in read_jsonl_models(review_path, ReviewQueueEntry, snap.warnings):
        snap.review_queue[entry.id] = entry

    # 9. Lifecycle ledger (pin/unpin/archive/unarchive overlays, preserving procedural & pinned immunity)
    natural_event_status: dict[str, str] = {ev_id: status for ev_id, (_, _, status) in snap.events.items()}
    natural_fact_status: dict[str, str] = {
        f_id: ("active" if fact.status == "archived" else fact.status)
        for f_id, (fact, _) in snap.facts.items()
    }
    for f_id, (fact, _) in snap.facts.items():
        if fact.status == "archived":
            snap.archived_at_by_id[f_id] = fact.updated_at

    lifecycle_path = cfg.paths.system_dir / "lifecycle.jsonl"
    for _, lev in read_jsonl_models(lifecycle_path, LifecycleEvent, snap.warnings):
        snap.lifecycle_events.append(lev)
        if not apply_lifecycle:
            continue
        iid = lev.item_id
        if iid in snap.procedural_rules:
            rule, ref = snap.procedural_rules[iid]
            if lev.action == "pin":
                snap.procedural_rules[iid] = (rule.model_copy(update={"pinned": True}), ref)
            elif lev.action == "unpin":
                snap.procedural_rules[iid] = (rule.model_copy(update={"pinned": False}), ref)
            else:
                snap.warnings.append(
                    f"Ignored lifecycle action '{lev.action}' for immune procedural rule '{iid}'."
                )
            continue

        if iid in snap.working_events:
            wev, ref = snap.working_events[iid]
            if lev.action == "pin":
                snap.working_events[iid] = (wev.model_copy(update={"pinned": True}), ref)
            elif lev.action == "unpin":
                snap.working_events[iid] = (wev.model_copy(update={"pinned": False}), ref)
            else:
                snap.warnings.append(
                    f"Ignored lifecycle action '{lev.action}' for working draft '{iid}'."
                )
            continue

        if iid in snap.events:
            ev, ref, status = snap.events[iid]
            if lev.action == "pin":
                snap.events[iid] = (ev.model_copy(update={"pinned": True}), ref, status)
            elif lev.action == "unpin":
                snap.events[iid] = (ev.model_copy(update={"pinned": False}), ref, status)
            elif lev.action == "archive":
                if ev.pinned:
                    snap.warnings.append(
                        f"Ignored archive lifecycle event for pinned item '{iid}'."
                    )
                else:
                    snap.events[iid] = (ev, ref, "archived")
                    snap.archived_at_by_id[iid] = lev.created_at
            elif lev.action == "unarchive":
                snap.events[iid] = (ev, ref, natural_event_status.get(iid, "raw"))
                snap.archived_at_by_id.pop(iid, None)
            continue

        if iid in snap.facts:
            fact, ref = snap.facts[iid]
            if lev.action == "pin":
                snap.facts[iid] = (fact.model_copy(update={"pinned": True}), ref)
            elif lev.action == "unpin":
                snap.facts[iid] = (fact.model_copy(update={"pinned": False}), ref)
            elif lev.action == "archive":
                if fact.status == "superseded" or fact.pinned:
                    snap.warnings.append(
                        f"Ignored archive lifecycle event for {'superseded' if fact.status == 'superseded' else 'pinned'} semantic fact '{iid}'."
                    )
                else:
                    snap.facts[iid] = (fact.model_copy(update={"status": "archived"}), ref)
                    snap.archived_at_by_id[iid] = lev.created_at
            elif lev.action == "unarchive":
                if fact.status == "archived":
                    restored = natural_fact_status.get(iid, "active")
                    snap.facts[iid] = (fact.model_copy(update={"status": restored}), ref)  # type: ignore[arg-type]
                    snap.archived_at_by_id.pop(iid, None)
            continue

    return snap
