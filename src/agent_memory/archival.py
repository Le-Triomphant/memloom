"""Cold-zone memory archival, decay evaluation, and durable lifecycle (pin/archive) transitions.

Deep L2 domain module with a narrow public surface:
- `ArchivalReport`
- `archive_cold_memories(...)`: evaluate & soft-archive cold episodic/semantic memories (never deletes)
- `set_item_lifecycle(...)`: explicit `pin` / `unpin` / `archive` / `unarchive` persisted to Vault SoT + SQLite

Hard invariants:
- `procedural` rules and `pinned=True` items are strictly immune to decay and archival.
- Never physically deletes any Vault JSONL record or vector; soft-archived items remain retrievable
  via `include_archived=True` and survive `rebuild()` via `vault/system/lifecycle.jsonl`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence

from agent_memory.config import AppConfig
from agent_memory.git_vault import snapshot_vault
from agent_memory.locking import acquire_db_lock, acquire_vault_lock
from agent_memory.schema import (
    LifecycleAction,
    LifecycleEvent,
    parse_utc_iso,
    utc_now_iso,
)
from agent_memory.store import MemoryStore
from agent_memory.vault_io import (
    append_lifecycle_event,
    load_vault_state,
    render_topic_markdown,
)

_VALID_LAYERS = {"working", "episodic", "semantic", "procedural"}
_VALID_LIFECYCLE_ACTIONS = {"pin", "unpin", "archive", "unarchive"}


@dataclass
class ArchivalReport:
    dry_run: bool
    evaluated_at: str
    thresholds: dict[str, Any]
    scanned_count: int = 0
    archived_count: int = 0
    skipped_procedural: int = 0
    skipped_pinned: int = 0
    skipped_working: int = 0
    skipped_already_archived: int = 0
    skipped_superseded: int = 0
    skipped_raw: int = 0
    skipped_recent: int = 0
    skipped_active_hits: int = 0
    skipped_high_confidence: int = 0
    candidates: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _compute_age_days(now_dt: datetime, created_at: str, updated_at: str, last_hit_at: str | None) -> float:
    timestamps = [parse_utc_iso(created_at), parse_utc_iso(updated_at)]
    if last_hit_at:
        timestamps.append(parse_utc_iso(last_hit_at))
    latest = max(timestamps)
    return max(0.0, (now_dt - latest).total_seconds() / 86400.0)


def _load_semantic_confidence_fallback(cfg: AppConfig) -> dict[str, float]:
    """Read SemanticFact confidence from Vault SoT without creating missing directories."""
    snap = load_vault_state(cfg, create_dirs=False)
    return {fid: float(fact.confidence) for fid, (fact, _) in snap.facts.items()}


def _rerender_semantic_topics(cfg: AppConfig, affected_ids: set[str]) -> None:
    if not affected_ids:
        return
    snap = load_vault_state(cfg)
    topics_to_render: set[str] = set()
    for iid in affected_ids:
        pair = snap.facts.get(iid)
        if pair is not None:
            topics_to_render.add(pair[0].topic_slug)
    for topic in sorted(topics_to_render):
        topic_facts = [f for f, _ in snap.facts.values() if f.topic_slug == topic]
        if topic_facts:
            render_topic_markdown(cfg, topic, topic_facts)


def archive_cold_memories(
    cfg: AppConfig,
    store: MemoryStore,
    *,
    dry_run: bool = False,
    min_age_days: float | None = None,
    max_hit_count: int | None = None,
    max_confidence: float | None = None,
    include_raw_episodic: bool | None = None,
    layers: Sequence[str] | None = None,
    now: datetime | None = None,
    actor: str = "archival",
) -> ArchivalReport:
    """Evaluate cold-zone archival eligibility and optionally soft-archive matching items."""
    age_days_limit = cfg.archival.min_age_days if min_age_days is None else float(min_age_days)
    hit_limit = cfg.archival.max_hit_count if max_hit_count is None else int(max_hit_count)
    conf_limit = cfg.archival.max_confidence if max_confidence is None else float(max_confidence)
    allow_raw_ep = (
        cfg.archival.include_raw_episodic
        if include_raw_episodic is None
        else bool(include_raw_episodic)
    )

    if age_days_limit < 0:
        raise ValueError("min_age_days must be >= 0")
    if hit_limit < 0:
        raise ValueError("max_hit_count must be >= 0")
    if not (0.0 <= conf_limit <= 1.0):
        raise ValueError("max_confidence must be in [0.0, 1.0]")

    target_layers: set[str] | None = None
    if layers is not None:
        cleaned = [str(l).strip() for l in layers if str(l).strip()]
        invalid = [l for l in cleaned if l not in _VALID_LAYERS]
        if invalid:
            raise ValueError(f"Unknown layer(s): {', '.join(invalid)}")
        target_layers = set(cleaned)

    now_dt = (now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)) if now else datetime.now(timezone.utc)
    evaluated_at = now_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    thresholds = {
        "min_age_days": age_days_limit,
        "max_hit_count": hit_limit,
        "max_confidence": conf_limit,
        "include_raw_episodic": allow_raw_ep,
        "layers": sorted(target_layers) if target_layers is not None else ["episodic", "semantic"],
    }
    report = ArchivalReport(dry_run=dry_run, evaluated_at=evaluated_at, thresholds=thresholds)

    rows = store.list_items_with_usage(read_only=dry_run)
    vault_conf_cache: dict[str, float] | None = None
    selected: list[dict[str, Any]] = []

    for row in rows:
        layer = str(row["layer"])
        if target_layers is not None and layer not in target_layers:
            continue

        report.scanned_count += 1
        status = str(row["status"])
        pinned = bool(row["pinned"])

        # Hard immunity gates (always enforced first)
        if layer == "procedural":
            report.skipped_procedural += 1
            continue
        if layer == "working":
            report.skipped_working += 1
            continue
        if status == "superseded":
            report.skipped_superseded += 1
            continue
        if status == "archived":
            report.skipped_already_archived += 1
            continue
        if pinned:
            report.skipped_pinned += 1
            continue

        if status == "raw":
            if not (layer == "episodic" and allow_raw_ep):
                report.skipped_raw += 1
                continue

        hit_count = int(row["hit_count"])
        if hit_count > hit_limit:
            report.skipped_active_hits += 1
            continue

        age_days = _compute_age_days(
            now_dt,
            str(row["created_at"]),
            str(row["updated_at"]),
            row["last_hit_at"],
        )
        if age_days < age_days_limit:
            report.skipped_recent += 1
            continue

        confidence: float | None = row["confidence"]
        if layer == "semantic":
            if confidence is None:
                if vault_conf_cache is None:
                    vault_conf_cache = _load_semantic_confidence_fallback(cfg)
                confidence = vault_conf_cache.get(str(row["id"]))
            if confidence is None:
                # Conservative fallback for raw/unmatched semantic items without confidence metadata.
                report.skipped_high_confidence += 1
                continue
            if confidence >= conf_limit:
                report.skipped_high_confidence += 1
                continue

        reason = (
            f"cold_zone: layer={layer}, status={status}, age_days={age_days:.1f}>={age_days_limit}, "
            f"hits={hit_count}<={hit_limit}"
            + (f", conf={confidence:.2f}<{conf_limit}" if confidence is not None else "")
        )
        selected.append(
            {
                "item_id": str(row["id"]),
                "layer": layer,
                "previous_status": status,
                "title": str(row["title"]),
                "age_days": round(age_days, 2),
                "hit_count": hit_count,
                "last_hit_at": row["last_hit_at"],
                "confidence": round(confidence, 4) if confidence is not None else None,
                "reason": reason,
            }
        )

    if dry_run or not selected:
        report.candidates = selected
        report.archived_count = 0
        return report

    # Execute durable soft-archival under vault -> db lock order with TOCTOU re-validation.
    applied: list[dict[str, Any]] = []
    affected_semantic_ids: set[str] = set()
    archived_ts = utc_now_iso()

    with (
        acquire_vault_lock(cfg.paths.locks_dir),
        acquire_db_lock(cfg.paths.locks_dir),
    ):
        conn = store.connect()
        try:
            # Re-verify current state under locks to prevent archiving concurrently pinned/updated items.
            cand_ids = [c["item_id"] for c in selected]
            ph = ",".join("?" for _ in cand_ids)
            live_rows = {
                str(r["id"]): r
                for r in conn.execute(
                    f"SELECT id, layer, status, pinned FROM items WHERE id IN ({ph})",
                    tuple(cand_ids),
                ).fetchall()
            }

            verified: list[dict[str, Any]] = []
            for cand in selected:
                iid = cand["item_id"]
                live = live_rows.get(iid)
                if live is None:
                    report.warnings.append(f"Skipped missing item during lock recheck: {iid}")
                    continue
                if str(live["layer"]) in {"procedural", "working"}:
                    continue
                if bool(live["pinned"]):
                    report.skipped_pinned += 1
                    continue
                if str(live["status"]) in {"archived", "superseded"}:
                    continue
                verified.append(cand)

            if verified:
                # 1. Append to Vault SoT ledger first (source of truth)
                for cand in verified:
                    lev = LifecycleEvent(
                        item_id=cand["item_id"],
                        action="archive",
                        reason=cand["reason"],
                        actor=actor,
                        created_at=archived_ts,
                    )
                    append_lifecycle_event(cfg, lev)
                    if cand["layer"] == "semantic":
                        affected_semantic_ids.add(cand["item_id"])

                # 2. Project soft-archived status into SQLite atomically
                conn.execute("BEGIN")
                for cand in verified:
                    conn.execute(
                        "UPDATE items SET status = 'archived', archived_at = ? WHERE id = ?",
                        (archived_ts, cand["item_id"]),
                    )
                conn.execute("COMMIT")
                applied = verified
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        if affected_semantic_ids:
            _rerender_semantic_topics(cfg, affected_semantic_ids)
        if applied:
            snapshot_vault(cfg, f"chore(vault): soft-archive {len(applied)} cold memory item(s)")

    report.candidates = applied
    report.archived_count = len(applied)
    return report


def set_item_lifecycle(
    cfg: AppConfig,
    store: MemoryStore,
    item_id: str,
    action: LifecycleAction,
    *,
    reason: str = "",
    actor: str = "user",
) -> dict[str, Any]:
    """Durably apply `pin`, `unpin`, `archive`, or `unarchive` to a single memory item."""
    if action not in _VALID_LIFECYCLE_ACTIONS:
        raise ValueError(
            f"Unsupported lifecycle action {action!r}; expected one of {sorted(_VALID_LIFECYCLE_ACTIONS)}"
        )

    with (
        acquire_vault_lock(cfg.paths.locks_dir),
        acquire_db_lock(cfg.paths.locks_dir),
    ):
        snap = load_vault_state(cfg)

        layer: str | None = None
        current_status: str | None = None
        current_pinned: bool = False
        natural_status: str = "consolidated"

        if item_id in snap.procedural_rules:
            rule, _ = snap.procedural_rules[item_id]
            layer = "procedural"
            current_status = "consolidated"
            natural_status = "consolidated"
            current_pinned = rule.pinned
        elif item_id in snap.working_events:
            wev, _ = snap.working_events[item_id]
            layer = "working"
            current_status = "raw"
            natural_status = "raw"
            current_pinned = wev.pinned
        elif item_id in snap.events:
            ev, ref, status = snap.events[item_id]
            layer = ev.layer
            current_status = status
            natural_status = (
                "consolidated"
                if (ref.startswith("episodic/") or item_id in snap.settlements)
                else "raw"
            )
            current_pinned = ev.pinned
        elif item_id in snap.facts:
            fact, _ = snap.facts[item_id]
            layer = "semantic"
            current_status = (
                "superseded"
                if fact.status == "superseded"
                else ("archived" if fact.status == "archived" else "consolidated")
            )
            natural_status = "superseded" if fact.status == "superseded" else "consolidated"
            current_pinned = fact.pinned
        else:
            raise KeyError(f"Memory item not found in vault: {item_id}")

        # Enforce immunity & validity invariants
        if action in {"archive", "unarchive"}:
            if layer == "procedural":
                raise ValueError("Procedural rules are immune to archival and cannot be archived.")
            if layer == "working":
                raise ValueError("Working drafts cannot be archived to the cold zone.")
            if current_status == "superseded":
                raise ValueError("Superseded items cannot be archived or unarchived.")
            if action == "archive" and current_pinned:
                raise ValueError(
                    f"Item '{item_id}' is pinned and immune to archival; unpin it first before archiving."
                )

        new_pinned = current_pinned
        new_status = current_status
        new_archived_at = snap.archived_at_by_id.get(item_id)
        ts = utc_now_iso()

        if action == "pin":
            new_pinned = True
        elif action == "unpin":
            new_pinned = False
        elif action == "archive":
            new_status = "archived"
            new_archived_at = ts
        elif action == "unarchive":
            if current_status == "archived":
                new_status = natural_status
                new_archived_at = None

        changed = (new_pinned != current_pinned) or (new_status != current_status)
        if not changed:
            res: dict[str, Any] = {
                "item_id": item_id,
                "layer": layer,
                "action": action,
                "changed": False,
                "status": current_status,
                "pinned": current_pinned,
                "archived_at": new_archived_at,
            }
            if action == "pin" and current_status == "archived":
                res["note"] = "Item is currently archived; run `unarchive` if you also want it back in default search."
            return res

        lev = LifecycleEvent(
            item_id=item_id,
            action=action,
            reason=reason.strip() or f"manual {action}",
            actor=actor,
            created_at=ts,
        )
        ref = append_lifecycle_event(cfg, lev)

        conn = store.connect()
        try:
            conn.execute("BEGIN")
            conn.execute(
                "UPDATE items SET status = ?, pinned = ?, archived_at = ? WHERE id = ?",
                (new_status, int(new_pinned), new_archived_at, item_id),
            )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        if layer == "semantic" and action in {"archive", "unarchive"}:
            _rerender_semantic_topics(cfg, {item_id})

        snapshot_vault(cfg, f"chore(vault): lifecycle {action} {item_id}")

        out: dict[str, Any] = {
            "item_id": item_id,
            "layer": layer,
            "action": action,
            "changed": True,
            "status": new_status,
            "pinned": new_pinned,
            "archived_at": new_archived_at,
            "lifecycle_ref": ref,
        }
        if action == "pin" and new_status == "archived":
            out["note"] = "Item is currently archived; run `unarchive` if you also want it back in default search."
        return out
