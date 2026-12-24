"""Formal schema evolution chain for SQLite (`PRAGMA user_version`) and Vault JSONL upcasting.

Deep module with a narrow public surface:
- SQLite: `CURRENT_DB_SCHEMA_VERSION`, `DB_MIGRATIONS`, `get_db_schema_version`, `migrate_sqlite`
- Vault SoT: `ALL_RECORD_KINDS`, `JSONL_UPCASTERS`, `upcast_record`
"""

from __future__ import annotations

import copy
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Sequence

from agent_memory.schema import DEFAULT_SCOPE, SCHEMA_VERSION

CURRENT_DB_SCHEMA_VERSION = 3

RecordKind = Literal[
    "MemoryEvent",
    "SettlementRecord",
    "SemanticFact",
    "ProceduralRule",
    "ConsolidationRun",
    "ReviewQueueEntry",
    "LifecycleEvent",
]

ALL_RECORD_KINDS: tuple[RecordKind, ...] = (
    "MemoryEvent",
    "SettlementRecord",
    "SemanticFact",
    "ProceduralRule",
    "ConsolidationRun",
    "ReviewQueueEntry",
    "LifecycleEvent",
)

RecordUpcaster = Callable[[dict[str, Any]], dict[str, Any]]


class SchemaVersionTooNewError(RuntimeError):
    """Raised when on-disk SQLite or Vault records have a higher schema version than this code supports."""


@dataclass(frozen=True)
class DbMigration:
    """Single ordered, idempotent SQLite schema migration step."""

    version: int
    name: str
    apply: Callable[[sqlite3.Connection], None]


def _migrate_db_v0_to_v1(conn: sqlite3.Connection) -> None:
    """Baseline v1: ensure `items.local_only` column and `item_usage` telemetry table exist."""
    tables = {
        str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if "items" in tables:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(items)").fetchall()}
        if "local_only" not in cols:
            conn.execute("ALTER TABLE items ADD COLUMN local_only INTEGER NOT NULL DEFAULT 0")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS item_usage (
            item_id TEXT PRIMARY KEY,
            hit_count INTEGER NOT NULL DEFAULT 0,
            last_hit_at TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_item_usage_last_hit ON item_usage(last_hit_at ASC)")


def _migrate_db_v1_to_v2(conn: sqlite3.Connection) -> None:
    """Schema v2: add `items.pinned`, `items.confidence`, and `items.archived_at` for cold-zone archival."""
    tables = {
        str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if "items" in tables:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(items)").fetchall()}
        if "pinned" not in cols:
            conn.execute("ALTER TABLE items ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
        if "confidence" not in cols:
            conn.execute("ALTER TABLE items ADD COLUMN confidence REAL")
        if "archived_at" not in cols:
            conn.execute("ALTER TABLE items ADD COLUMN archived_at TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_items_pinned ON items(pinned)")


def _migrate_db_v2_to_v3(conn: sqlite3.Connection) -> None:
    """Schema v3: add `items.scope`, `items.valid_from`, and `items.valid_to` plus scoped/validity indexes."""
    tables = {
        str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if "items" in tables:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(items)").fetchall()}
        if "scope" not in cols:
            conn.execute(
                f"ALTER TABLE items ADD COLUMN scope TEXT NOT NULL DEFAULT '{DEFAULT_SCOPE}'"
            )
        if "valid_from" not in cols:
            conn.execute("ALTER TABLE items ADD COLUMN valid_from TEXT")
        if "valid_to" not in cols:
            conn.execute("ALTER TABLE items ADD COLUMN valid_to TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_items_scope ON items(scope)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_items_validity ON items(valid_from, valid_to)")


DB_MIGRATIONS: tuple[DbMigration, ...] = (
    DbMigration(
        version=1,
        name="baseline_local_only_and_item_usage",
        apply=_migrate_db_v0_to_v1,
    ),
    DbMigration(
        version=2,
        name="add_items_pinned_confidence_archived_at",
        apply=_migrate_db_v1_to_v2,
    ),
    DbMigration(
        version=3,
        name="add_items_scope_and_validity_window",
        apply=_migrate_db_v2_to_v3,
    ),
)


def _validate_migrations(migrations: Sequence[DbMigration]) -> tuple[DbMigration, ...]:
    ordered = tuple(migrations)
    expected = 1
    for mig in ordered:
        if mig.version != expected:
            raise ValueError(
                f"DB_MIGRATIONS must be strictly contiguous starting at 1; "
                f"expected version {expected}, got {mig.version} ({mig.name})"
            )
        if not mig.name.strip():
            raise ValueError(f"Migration v{mig.version} must have a non-empty name")
        expected += 1
    return ordered


def get_db_schema_version(conn: sqlite3.Connection) -> int:
    """Read SQLite `PRAGMA user_version` as an integer."""
    row = conn.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row is not None else 0


def migrate_sqlite(
    conn: sqlite3.Connection,
    *,
    migrations: Sequence[DbMigration] = DB_MIGRATIONS,
    target_version: int | None = None,
) -> list[int]:
    """Upgrade SQLite schema monotonically using `PRAGMA user_version` and ordered `DB_MIGRATIONS`.

    Returns the list of migration version numbers applied in this call.
    """
    ordered = _validate_migrations(migrations)
    max_supported = ordered[-1].version if ordered else 0
    goal = max_supported if target_version is None else int(target_version)
    if goal < 0 or goal > max_supported:
        raise ValueError(f"target_version {goal} out of supported range [0, {max_supported}]")

    current = get_db_schema_version(conn)
    if current < 0:
        raise ValueError(f"Invalid negative SQLite PRAGMA user_version: {current}")
    if current > goal:
        raise SchemaVersionTooNewError(
            f"SQLite database user_version ({current}) is newer than supported version ({goal}); "
            "upgrade agent-memory before opening this database."
        )
    if current == goal:
        return []

    applied: list[int] = []
    for mig in ordered:
        if mig.version <= current:
            continue
        if mig.version > goal:
            break

        if conn.in_transaction:
            sp = f"sp_agent_memory_mig_v{mig.version}"
            conn.execute(f"SAVEPOINT {sp}")
            try:
                mig.apply(conn)
                conn.execute(f"PRAGMA user_version = {int(mig.version)}")
                conn.execute(f"RELEASE SAVEPOINT {sp}")
            except Exception:
                conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                conn.execute(f"RELEASE SAVEPOINT {sp}")
                raise
        else:
            conn.execute("BEGIN")
            try:
                mig.apply(conn)
                conn.execute(f"PRAGMA user_version = {int(mig.version)}")
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

        applied.append(mig.version)
        current = mig.version

    return applied


# ---------------------------------------------------------------------------
# Vault JSONL / frontmatter record upcast chain
# ---------------------------------------------------------------------------


def _upcast_memory_event_v0_to_v1(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 1
    rec.setdefault("layer", "episodic")
    rec.setdefault("title", "")
    rec.setdefault("tags", [])
    rec.setdefault("local_only", False)
    rec.setdefault("metadata", {})
    return rec


def _upcast_settlement_v0_to_v1(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 1
    return rec


def _upcast_semantic_fact_v0_to_v1(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 1
    rec.setdefault("l1_outline", [])
    rec.setdefault("tags", [])
    rec.setdefault("confidence", 0.85)
    rec.setdefault("status", "active")
    rec.setdefault("supersedes_id", None)
    rec.setdefault("conflict_with_ids", [])
    rec.setdefault("local_only", False)
    return rec


def _upcast_procedural_rule_v0_to_v1(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 1
    rec.setdefault("tags", [])
    rec.setdefault("source_ids", [])
    rec.setdefault("approved_by", "user")
    rec.setdefault("approved_review_id", None)
    rec.setdefault("local_only", False)
    return rec


def _upcast_consolidation_run_v0_to_v1(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 1
    rec.setdefault("input_event_ids", [])
    rec.setdefault("items_out", 0)
    rec.setdefault("review_created", 0)
    rec.setdefault("status", "running")
    return rec


def _upcast_review_queue_entry_v0_to_v1(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 1
    rec.setdefault("proposed", {})
    rec.setdefault("evidence_ids", [])
    rec.setdefault("status", "pending")
    return rec


def _upcast_lifecycle_event_v0_to_v1(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 1
    rec.setdefault("reason", "")
    rec.setdefault("actor", "system")
    return rec


def _upcast_memory_event_v1_to_v2(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 2
    rec.setdefault("pinned", False)
    return rec


def _upcast_settlement_v1_to_v2(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 2
    return rec


def _upcast_semantic_fact_v1_to_v2(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 2
    rec.setdefault("pinned", False)
    return rec


def _upcast_procedural_rule_v1_to_v2(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 2
    rec.setdefault("pinned", False)
    return rec


def _upcast_consolidation_run_v1_to_v2(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 2
    return rec


def _upcast_review_queue_entry_v1_to_v2(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 2
    return rec


def _upcast_lifecycle_event_v1_to_v2(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 2
    rec.setdefault("reason", "")
    rec.setdefault("actor", "system")
    return rec


def _upcast_memory_event_v2_to_v3(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 3
    rec.setdefault("scope", DEFAULT_SCOPE)
    return rec


def _upcast_settlement_v2_to_v3(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 3
    return rec


def _upcast_semantic_fact_v2_to_v3(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 3
    rec.setdefault("scope", DEFAULT_SCOPE)
    rec.setdefault("valid_from", None)
    rec.setdefault("valid_to", None)
    return rec


def _upcast_procedural_rule_v2_to_v3(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 3
    rec.setdefault("scope", DEFAULT_SCOPE)
    return rec


def _upcast_consolidation_run_v2_to_v3(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 3
    return rec


def _upcast_review_queue_entry_v2_to_v3(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 3
    return rec


def _upcast_lifecycle_event_v2_to_v3(rec: dict[str, Any]) -> dict[str, Any]:
    rec["schema_version"] = 3
    return rec


JSONL_UPCASTERS: dict[tuple[RecordKind, int], RecordUpcaster] = {
    ("MemoryEvent", 0): _upcast_memory_event_v0_to_v1,
    ("SettlementRecord", 0): _upcast_settlement_v0_to_v1,
    ("SemanticFact", 0): _upcast_semantic_fact_v0_to_v1,
    ("ProceduralRule", 0): _upcast_procedural_rule_v0_to_v1,
    ("ConsolidationRun", 0): _upcast_consolidation_run_v0_to_v1,
    ("ReviewQueueEntry", 0): _upcast_review_queue_entry_v0_to_v1,
    ("LifecycleEvent", 0): _upcast_lifecycle_event_v0_to_v1,
    ("MemoryEvent", 1): _upcast_memory_event_v1_to_v2,
    ("SettlementRecord", 1): _upcast_settlement_v1_to_v2,
    ("SemanticFact", 1): _upcast_semantic_fact_v1_to_v2,
    ("ProceduralRule", 1): _upcast_procedural_rule_v1_to_v2,
    ("ConsolidationRun", 1): _upcast_consolidation_run_v1_to_v2,
    ("ReviewQueueEntry", 1): _upcast_review_queue_entry_v1_to_v2,
    ("LifecycleEvent", 1): _upcast_lifecycle_event_v1_to_v2,
    ("MemoryEvent", 2): _upcast_memory_event_v2_to_v3,
    ("SettlementRecord", 2): _upcast_settlement_v2_to_v3,
    ("SemanticFact", 2): _upcast_semantic_fact_v2_to_v3,
    ("ProceduralRule", 2): _upcast_procedural_rule_v2_to_v3,
    ("ConsolidationRun", 2): _upcast_consolidation_run_v2_to_v3,
    ("ReviewQueueEntry", 2): _upcast_review_queue_entry_v2_to_v3,
    ("LifecycleEvent", 2): _upcast_lifecycle_event_v2_to_v3,
}


def upcast_record(
    record_kind: RecordKind,
    payload: Mapping[str, Any],
    *,
    target_version: int = SCHEMA_VERSION,
    upcasters: Mapping[tuple[RecordKind, int], RecordUpcaster] | None = None,
) -> dict[str, Any]:
    """Upcast a raw Vault JSONL/frontmatter mapping monotonically to `target_version`.

    Records missing `schema_version` (or with `schema_version=None`) are treated as legacy v0.
    Records newer than `target_version` raise `SchemaVersionTooNewError` instead of silently dropping fields.
    """
    if record_kind not in ALL_RECORD_KINDS:
        raise ValueError(f"Unknown vault record kind: {record_kind!r}")
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected mapping payload for {record_kind}, got {type(payload).__name__}")

    rec = copy.deepcopy(dict(payload))
    raw_ver = rec.get("schema_version")
    if raw_ver is None:
        version = 0
    elif isinstance(raw_ver, bool) or not isinstance(raw_ver, int):
        raise ValueError(f"Invalid schema_version {raw_ver!r} on {record_kind}")
    else:
        version = raw_ver

    if version < 0:
        raise ValueError(f"Negative schema_version {version} on {record_kind}")
    if version > target_version:
        raise SchemaVersionTooNewError(
            f"{record_kind} record has schema_version={version}, newer than supported version={target_version}"
        )

    registry = JSONL_UPCASTERS if upcasters is None else upcasters
    while version < target_version:
        fn = registry.get((record_kind, version))
        if fn is None:
            raise LookupError(
                f"Missing upcaster for {record_kind} from schema_version={version} to {version + 1}"
            )
        rec = fn(rec)
        next_ver = rec.get("schema_version")
        if next_ver != version + 1:
            raise ValueError(
                f"Upcaster ({record_kind}, v{version}) produced schema_version={next_ver!r}, expected {version + 1}"
            )
        version = next_ver

    return rec
