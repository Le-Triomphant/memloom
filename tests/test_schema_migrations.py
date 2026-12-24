"""Tests for formal SQLite `PRAGMA user_version` migrations and Vault JSONL upcasting."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, get_args

import pytest

from agent_memory.cli import main as cli_main
from agent_memory.config import load_config
from agent_memory.migrations import (
    ALL_RECORD_KINDS,
    CURRENT_DB_SCHEMA_VERSION,
    DB_MIGRATIONS,
    JSONL_UPCASTERS,
    DbMigration,
    RecordKind,
    SchemaVersionTooNewError,
    get_db_schema_version,
    migrate_sqlite,
    upcast_record,
)
from agent_memory.schema import (
    SCHEMA_VERSION,
    ConsolidationRun,
    LifecycleEvent,
    MemoryEvent,
    ProceduralRule,
    ReviewQueueEntry,
    SemanticFact,
    SettlementRecord,
)
from agent_memory.store import MemoryStore
from agent_memory.vault_io import load_vault_state


def _make_home(tmp_path: Path) -> Path:
    home = tmp_path / "mem_home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text("[vault_git]\nauto_commit = false\n", encoding="utf-8")
    return home


def _create_legacy_v0_db(db_path: Path) -> None:
    """Create a legacy v0 SQLite snapshot: user_version=0, missing `items.local_only` and `item_usage`."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE items (
                id TEXT PRIMARY KEY,
                layer TEXT NOT NULL,
                source_agent TEXT NOT NULL,
                source_ref TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                l0_summary TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'raw',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                supersedes_id TEXT,
                content_hash TEXT NOT NULL,
                trust_level TEXT NOT NULL DEFAULT 'untrusted_memory'
            );
            CREATE TABLE chunks (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                item_id TEXT NOT NULL,
                chunk_idx INTEGER NOT NULL,
                raw_text TEXT NOT NULL,
                segmented_text TEXT NOT NULL,
                token_est INTEGER NOT NULL,
                chunk_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE embed_models (
                fingerprint TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                table_name TEXT UNIQUE NOT NULL,
                model_id TEXT NOT NULL,
                target_dim INTEGER NOT NULL,
                supports_mrl INTEGER NOT NULL,
                normalized INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );
            CREATE TABLE chunk_embeddings (
                chunk_rowid INTEGER NOT NULL,
                fingerprint TEXT NOT NULL,
                chunk_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (chunk_rowid, fingerprint)
            );
            CREATE TABLE pending_embed (
                chunk_rowid INTEGER NOT NULL,
                fingerprint TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                queued_at TEXT NOT NULL,
                PRIMARY KEY (chunk_rowid, fingerprint)
            );
            INSERT INTO items
                (id, layer, source_agent, source_ref, title, l0_summary, tags_json, status,
                 created_at, updated_at, supersedes_id, content_hash, trust_level)
            VALUES
                ('evt_legacy_1', 'episodic', 'legacy', 'inbox/2026-01-01.jsonl#L1',
                 'Legacy Title', 'Legacy Title', '["legacy"]', 'raw',
                 '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', NULL, 'abc123', 'untrusted_memory');
            INSERT INTO chunks
                (item_id, chunk_idx, raw_text, segmented_text, token_est, chunk_hash, created_at)
            VALUES
                ('evt_legacy_1', 0, 'legacy body', 'legacy body', 4, 'chash1', '2026-01-01T00:00:00Z');
            PRAGMA user_version = 0;
            """
        )
        conn.commit()
    finally:
        conn.close()


def test_migration_registries_contract_integrity() -> None:
    assert DB_MIGRATIONS[-1].version == CURRENT_DB_SCHEMA_VERSION
    assert [m.version for m in DB_MIGRATIONS] == list(range(1, CURRENT_DB_SCHEMA_VERSION + 1))

    assert set(ALL_RECORD_KINDS) == set(get_args(RecordKind))
    schema_model_names = {
        MemoryEvent.__name__,
        SettlementRecord.__name__,
        SemanticFact.__name__,
        ProceduralRule.__name__,
        ConsolidationRun.__name__,
        ReviewQueueEntry.__name__,
        LifecycleEvent.__name__,
    }
    assert set(ALL_RECORD_KINDS) == schema_model_names

    for kind in ALL_RECORD_KINDS:
        for ver in range(0, SCHEMA_VERSION):
            assert (kind, ver) in JSONL_UPCASTERS, f"Missing upcaster for ({kind}, v{ver})"


def test_legacy_v0_sqlite_snapshot_upgrades_in_place_and_is_idempotent(
    tmp_path: Path, capsys
) -> None:
    home = _make_home(tmp_path)
    cfg = load_config(home, load_dotenv_file=False)
    _create_legacy_v0_db(cfg.paths.db_path)

    # Read-only doctor detects behind user_version=0 as warning WITHOUT mutating the DB.
    rc_before = cli_main(["--root", str(home), "doctor"])
    rep_before = json.loads(capsys.readouterr().out)
    assert rc_before == 0
    assert rep_before["status"] == "warn"
    assert rep_before["checks"]["db_schema"]["current_version"] == 0
    assert rep_before["checks"]["db_schema"]["expected_version"] == CURRENT_DB_SCHEMA_VERSION
    assert any("user_version" in w for w in rep_before["warnings"])

    rc_strict = cli_main(["--root", str(home), "doctor", "--strict"])
    _ = json.loads(capsys.readouterr().out)
    assert rc_strict == 1

    # Confirm doctor left user_version untouched at 0.
    conn_ro = sqlite3.connect(str(cfg.paths.db_path))
    try:
        assert get_db_schema_version(conn_ro) == 0
    finally:
        conn_ro.close()

    # Running store.initialize() upgrades v0 -> v1 cleanly, preserving existing rows.
    store = MemoryStore(cfg)
    store.initialize()

    conn = store.connect_readonly()
    try:
        assert get_db_schema_version(conn) == CURRENT_DB_SCHEMA_VERSION
        item = store.get_item("evt_legacy_1")
        assert item is not None
        assert item["title"] == "Legacy Title"
        assert item["local_only"] is False
        # item_usage table now exists and works.
        tables = {
            str(r["name"])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert "item_usage" in tables
    finally:
        conn.close()

    # Second migration call is a no-op (idempotent).
    conn_rw = store.connect()
    try:
        assert migrate_sqlite(conn_rw) == []
    finally:
        conn_rw.close()

    rc_after = cli_main(["--root", str(home), "doctor"])
    rep_after = json.loads(capsys.readouterr().out)
    assert rc_after == 0
    assert rep_after["checks"]["db_schema"]["ok"] is True
    assert rep_after["checks"]["db_schema"]["current_version"] == CURRENT_DB_SCHEMA_VERSION


def test_sqlite_multistep_migration_chain_and_atomic_rollback(tmp_path: Path) -> None:
    db_path = tmp_path / "chain.db"
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        migs = (
            DbMigration(
                1,
                "create_demo",
                lambda c: c.execute("CREATE TABLE demo (id INTEGER PRIMARY KEY, val TEXT)"),
            ),
            DbMigration(
                2,
                "add_note_col",
                lambda c: c.execute("ALTER TABLE demo ADD COLUMN note TEXT DEFAULT ''"),
            ),
            DbMigration(
                3,
                "failing_step",
                lambda c: (
                    c.execute("INSERT INTO demo (id, val, note) VALUES (1, 'partial', 'x')"),
                    (_ for _ in ()).throw(RuntimeError("boom in v3")),
                ),
            ),
        )

        # Apply up to v2 inside an outer transaction (savepoint path).
        conn.execute("BEGIN")
        applied = migrate_sqlite(conn, migrations=migs, target_version=2)
        conn.execute("COMMIT")
        assert applied == [1, 2]
        assert get_db_schema_version(conn) == 2

        # Attempt v3: must fail atomically and leave user_version at 2 with zero partial writes.
        with pytest.raises(RuntimeError, match="boom in v3"):
            migrate_sqlite(conn, migrations=migs)

        assert get_db_schema_version(conn) == 2
        assert conn.execute("SELECT COUNT(*) FROM demo").fetchone()[0] == 0
    finally:
        conn.close()


def test_future_sqlite_user_version_rejected_by_store_and_doctor(
    tmp_path: Path, capsys
) -> None:
    home = _make_home(tmp_path)
    cfg = load_config(home, load_dotenv_file=False)
    store = MemoryStore(cfg)
    store.initialize()

    conn = store.connect()
    try:
        conn.execute("PRAGMA user_version = 999")
    finally:
        conn.close()

    with pytest.raises(SchemaVersionTooNewError, match="999"):
        store.initialize()

    with pytest.raises(SchemaVersionTooNewError, match="999"):
        store.rebuild()

    rc = cli_main(["--root", str(home), "doctor"])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert rep["ok"] is False
    assert rep["checks"]["db_schema"]["current_version"] == 999
    assert any("999" in e for e in rep["errors"])


def test_legacy_v0_vault_fixtures_upcast_cleanly_across_load_and_rebuild(tmp_path: Path) -> None:
    """Legacy vault files missing `schema_version` and `local_only` upgrade seamlessly with zero backfill."""
    home = _make_home(tmp_path)
    cfg = load_config(home, load_dotenv_file=False)
    for d in (
        cfg.paths.inbox_dir,
        cfg.paths.working_dir,
        cfg.paths.semantic_dir,
        cfg.paths.procedural_dir,
        cfg.paths.system_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Legacy inbox JSONL event (no schema_version, no local_only, no tags/metadata)
    (cfg.paths.inbox_dir / "2026-01-01.jsonl").write_text(
        json.dumps(
            {
                "id": "evt_old_001",
                "source_agent": "legacy-cli",
                "content": "Legacy inbox event without schema_version",
                "created_at": "2026-01-01T00:00:00Z",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # Legacy working draft JSON (no schema_version, no local_only)
    (cfg.paths.working_dir / "evt_work_001.json").write_text(
        json.dumps(
            {
                "id": "evt_work_001",
                "layer": "working",
                "source_agent": "legacy-cli",
                "title": "Old Draft",
                "content": "Legacy working draft body",
                "created_at": "2026-01-01T01:00:00Z",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Legacy semantic fact (no schema_version, no local_only, no status/l1_outline)
    (cfg.paths.semantic_dir / "facts.jsonl").write_text(
        json.dumps(
            {
                "id": "fct_old_001",
                "topic_slug": "legacy-topic",
                "title": "Legacy Fact",
                "claim": "Legacy semantic claim text",
                "l0_summary": "Legacy summary",
                "source_ids": ["evt_old_001"],
                "created_at": "2026-01-01T02:00:00Z",
                "updated_at": "2026-01-01T02:00:00Z",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # Legacy procedural Markdown (frontmatter omits schema_version and local_only)
    (cfg.paths.procedural_dir / "legacy-rule.md").write_text(
        "---\n"
        "id: prc_old_001\n"
        "slug: legacy-rule\n"
        "title: Legacy Rule\n"
        "created_at: '2026-01-01T03:00:00Z'\n"
        "updated_at: '2026-01-01T03:00:00Z'\n"
        "---\n\n"
        "# Legacy Rule\n\n"
        "Always verify migrations with fixtures.\n",
        encoding="utf-8",
    )

    # Legacy system ledgers (consolidation_runs + review_queue + settlements without schema_version)
    (cfg.paths.system_dir / "consolidation_runs.jsonl").write_text(
        json.dumps(
            {
                "run_id": "run_old_001",
                "trigger_reason": "manual",
                "model_id": "legacy-model",
                "items_in": 1,
                "started_at": "2026-01-01T04:00:00Z",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (cfg.paths.system_dir / "review_queue.jsonl").write_text(
        json.dumps(
            {
                "id": "rev_old_001",
                "action_type": "update_procedural",
                "reason": "Legacy pending review",
                "created_at": "2026-01-01T05:00:00Z",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Future-version JSONL record must NOT silently pass; it must emit a warning and be skipped.
    (cfg.paths.inbox_dir / "2026-01-02.jsonl").write_text(
        json.dumps(
            {
                "id": "evt_future_999",
                "schema_version": 99,
                "source_agent": "future-agent",
                "content": "From the future",
                "created_at": "2026-01-02T00:00:00Z",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    snap = load_vault_state(cfg)
    assert "evt_old_001" in snap.events
    assert snap.events["evt_old_001"][0].schema_version == SCHEMA_VERSION
    assert snap.events["evt_old_001"][0].local_only is False

    assert "evt_work_001" in snap.working_events
    assert snap.working_events["evt_work_001"][0].schema_version == SCHEMA_VERSION

    assert "fct_old_001" in snap.facts
    assert snap.facts["fct_old_001"][0].schema_version == SCHEMA_VERSION
    assert snap.facts["fct_old_001"][0].local_only is False

    assert "prc_old_001" in snap.procedural_rules
    assert snap.procedural_rules["prc_old_001"][0].schema_version == SCHEMA_VERSION
    assert snap.procedural_rules["prc_old_001"][0].local_only is False

    assert "run_old_001" in snap.consolidation_runs
    assert "rev_old_001" in snap.review_queue

    assert "evt_future_999" not in snap.events
    assert any("schema_version=99" in w for w in snap.warnings)

    store = MemoryStore(cfg)
    rep = store.rebuild(preserve_vectors=False)
    assert rep.items_indexed == 4
    assert rep.runs_projected == 1
    assert rep.reviews_projected == 1

    conn = store.connect_readonly()
    try:
        assert get_db_schema_version(conn) == CURRENT_DB_SCHEMA_VERSION
    finally:
        conn.close()


def test_upcast_record_multistep_chain_and_negative_cases() -> None:
    original: dict[str, Any] = {"id": "evt_1", "source_agent": "a", "content": "hi"}

    def _v1_to_v2(rec: dict[str, Any]) -> dict[str, Any]:
        rec["schema_version"] = 2
        rec["migrated_v2"] = True
        return rec

    custom_registry = {
        **JSONL_UPCASTERS,
        ("MemoryEvent", 1): _v1_to_v2,
    }
    upgraded = upcast_record("MemoryEvent", original, target_version=2, upcasters=custom_registry)
    assert upgraded["schema_version"] == 2
    assert upgraded["local_only"] is False
    assert upgraded["migrated_v2"] is True
    assert "schema_version" not in original, "upcast_record must not mutate caller payload"

    with pytest.raises(SchemaVersionTooNewError):
        upcast_record("MemoryEvent", {"schema_version": SCHEMA_VERSION + 1})

    with pytest.raises(ValueError, match="Invalid schema_version"):
        upcast_record("MemoryEvent", {"schema_version": True})

    with pytest.raises(ValueError, match="Negative schema_version"):
        upcast_record("MemoryEvent", {"schema_version": -1})


def test_negative_user_version_and_missing_tables_and_frontmatter_strictness(
    tmp_path: Path, capsys
) -> None:
    from agent_memory.vault_io import parse_procedural_markdown

    # 1. Negative PRAGMA user_version is rejected BEFORE running DDL and reported as doctor error.
    home_neg = _make_home(tmp_path / "neg")
    cfg_neg = load_config(home_neg, load_dotenv_file=False)
    cfg_neg.paths.db_path.parent.mkdir(parents=True, exist_ok=True)
    raw_conn = sqlite3.connect(str(cfg_neg.paths.db_path))
    try:
        raw_conn.execute("PRAGMA user_version = -5")
        raw_conn.commit()
    finally:
        raw_conn.close()

    store_neg = MemoryStore(cfg_neg)
    with pytest.raises(ValueError, match="negative"):
        store_neg.initialize()

    # Confirm no DDL tables were created when negative user_version was rejected.
    chk_conn = sqlite3.connect(str(cfg_neg.paths.db_path))
    try:
        tables = chk_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        assert tables == []
    finally:
        chk_conn.close()

    rc_neg = cli_main(["--root", str(home_neg), "doctor"])
    rep_neg = json.loads(capsys.readouterr().out)
    assert rc_neg == 1
    assert rep_neg["ok"] is False
    assert any("negative" in e.lower() for e in rep_neg["errors"])

    # 2. Missing required tables with current user_version marks db_schema.ok=False consistently.
    home_miss = _make_home(tmp_path / "miss")
    cfg_miss = load_config(home_miss, load_dotenv_file=False)
    cfg_miss.paths.db_path.parent.mkdir(parents=True, exist_ok=True)
    m_conn = sqlite3.connect(str(cfg_miss.paths.db_path))
    try:
        m_conn.execute(f"PRAGMA user_version = {CURRENT_DB_SCHEMA_VERSION}")
        m_conn.commit()
    finally:
        m_conn.close()

    rc_miss = cli_main(["--root", str(home_miss), "doctor"])
    rep_miss = json.loads(capsys.readouterr().out)
    assert rc_miss == 1
    assert rep_miss["checks"]["db_schema"]["ok"] is False
    assert "items" in rep_miss["checks"]["db_schema"]["missing_tables"]

    # 3. Standalone (no outer transaction) multi-step migration rolls back failing step cleanly.
    db_no_tx = tmp_path / "no_outer_tx.db"
    c2 = sqlite3.connect(str(db_no_tx), isolation_level=None)
    try:
        migs = (
            DbMigration(1, "s1", lambda c: c.execute("CREATE TABLE t1 (id INTEGER PRIMARY KEY)")),
            DbMigration(
                2,
                "s2_fail",
                lambda c: (
                    c.execute("INSERT INTO t1 (id) VALUES (42)"),
                    (_ for _ in ()).throw(RuntimeError("fail_v2")),
                ),
            ),
        )
        with pytest.raises(RuntimeError, match="fail_v2"):
            migrate_sqlite(c2, migrations=migs)
        assert get_db_schema_version(c2) == 1
        assert c2.execute("SELECT COUNT(*) FROM t1").fetchone()[0] == 0
    finally:
        c2.close()

    # 4. Procedural frontmatter preserves unknown keys (rejected by extra="forbid") and avoids coercing int IDs.
    bad_extra = tmp_path / "bad_extra.md"
    bad_extra.write_text(
        "---\n"
        "id: prc_extra_1\n"
        "schema_version: 1\n"
        "slug: bad-extra\n"
        "title: Extra Key\n"
        "typo_unknown_key: oops\n"
        "created_at: '2026-01-01T00:00:00Z'\n"
        "updated_at: '2026-01-01T00:00:00Z'\n"
        "---\n\n# Extra Key\n\nBody.\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception):
        parse_procedural_markdown(bad_extra)

    bad_type = tmp_path / "bad_type.md"
    bad_type.write_text(
        "---\n"
        "id: 12345\n"
        "schema_version: 1\n"
        "slug: bad-type\n"
        "title: Numeric ID\n"
        "created_at: '2026-01-01T00:00:00Z'\n"
        "updated_at: '2026-01-01T00:00:00Z'\n"
        "---\n\n# Numeric ID\n\nBody.\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception):
        parse_procedural_markdown(bad_type)


def _create_legacy_v1_db(db_path: Path) -> None:
    """Create a v1 SQLite snapshot: user_version=1, has items.local_only + item_usage, lacks v2 archival cols."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE items (
                id TEXT PRIMARY KEY,
                layer TEXT NOT NULL,
                source_agent TEXT NOT NULL,
                source_ref TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                l0_summary TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'raw',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                supersedes_id TEXT,
                content_hash TEXT NOT NULL,
                trust_level TEXT NOT NULL DEFAULT 'untrusted_memory',
                local_only INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE chunks (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                item_id TEXT NOT NULL,
                chunk_idx INTEGER NOT NULL,
                raw_text TEXT NOT NULL,
                segmented_text TEXT NOT NULL,
                token_est INTEGER NOT NULL,
                chunk_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE embed_models (
                fingerprint TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                table_name TEXT UNIQUE NOT NULL,
                model_id TEXT NOT NULL,
                target_dim INTEGER NOT NULL,
                supports_mrl INTEGER NOT NULL,
                normalized INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );
            CREATE TABLE chunk_embeddings (
                chunk_rowid INTEGER NOT NULL,
                fingerprint TEXT NOT NULL,
                chunk_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (chunk_rowid, fingerprint)
            );
            CREATE TABLE pending_embed (
                chunk_rowid INTEGER NOT NULL,
                fingerprint TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                queued_at TEXT NOT NULL,
                PRIMARY KEY (chunk_rowid, fingerprint)
            );
            CREATE TABLE item_usage (
                item_id TEXT PRIMARY KEY,
                hit_count INTEGER NOT NULL DEFAULT 0,
                last_hit_at TEXT
            );
            INSERT INTO items
                (id, layer, source_agent, source_ref, title, l0_summary, tags_json, status,
                 created_at, updated_at, supersedes_id, content_hash, trust_level, local_only)
            VALUES
                ('fct_v1_snap', 'semantic', 'consolidator', 'semantic/facts.jsonl#L1',
                 'V1 Fact', 'V1 Fact', '["v1"]', 'consolidated',
                 '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', NULL, 'h_v1', 'untrusted_memory', 0);
            INSERT INTO chunks
                (item_id, chunk_idx, raw_text, segmented_text, token_est, chunk_hash, created_at)
            VALUES
                ('fct_v1_snap', 0, 'v1 semantic claim body', 'v1 semantic claim body', 6, 'ch_v1', '2026-01-01T00:00:00Z');
            INSERT INTO item_usage (item_id, hit_count, last_hit_at)
            VALUES ('fct_v1_snap', 3, '2026-05-01T00:00:00Z');
            PRAGMA user_version = 1;
            """
        )
        conn.commit()
    finally:
        conn.close()


def test_v1_sqlite_and_vault_snapshot_upgrades_to_v2(tmp_path: Path, capsys) -> None:
    """Verify v1 SQLite snapshot and v1 Vault JSONL/frontmatter records upgrade cleanly to v2."""
    home = _make_home(tmp_path)
    cfg = load_config(home, load_dotenv_file=False)
    _create_legacy_v1_db(cfg.paths.db_path)

    # Seed v1 Vault files without `pinned` field (schema_version=1).
    (cfg.paths.inbox_dir).mkdir(parents=True, exist_ok=True)
    (cfg.paths.semantic_dir).mkdir(parents=True, exist_ok=True)
    (cfg.paths.procedural_dir).mkdir(parents=True, exist_ok=True)
    (cfg.paths.inbox_dir / "2026-02-01.jsonl").write_text(
        json.dumps(
            {
                "id": "evt_v1_001",
                "schema_version": 1,
                "layer": "episodic",
                "source_agent": "legacy-v1",
                "title": "V1 Event",
                "content": "Event written under schema v1 without pinned key.",
                "tags": ["v1"],
                "created_at": "2026-02-01T00:00:00Z",
                "content_hash": "hash_evt_v1",
                "local_only": False,
                "metadata": {},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (cfg.paths.semantic_dir / "facts.jsonl").write_text(
        json.dumps(
            {
                "id": "fct_v1_snap",
                "schema_version": 1,
                "topic_slug": "v1-topic",
                "title": "V1 Fact",
                "claim": "Fact written under schema v1 without pinned key.",
                "l0_summary": "V1 Fact",
                "l1_outline": [],
                "tags": ["v1"],
                "source_ids": ["evt_v1_001"],
                "confidence": 0.72,
                "status": "active",
                "supersedes_id": None,
                "conflict_with_ids": [],
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
                "content_hash": "hash_fct_v1",
                "local_only": False,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (cfg.paths.procedural_dir / "v1-rule.md").write_text(
        "---\n"
        "id: prc_v1_001\n"
        "schema_version: 1\n"
        "slug: v1-rule\n"
        "title: V1 Rule\n"
        "tags: [v1]\n"
        "source_ids: []\n"
        "approved_by: user\n"
        "approved_review_id: null\n"
        "created_at: '2026-01-01T00:00:00Z'\n"
        "updated_at: '2026-01-01T00:00:00Z'\n"
        "content_hash: hash_prc_v1\n"
        "local_only: false\n"
        "---\n\n# V1 Rule\n\nProcedural rule from v1.\n",
        encoding="utf-8",
    )

    # Read-only doctor detects user_version=1 behind expected=2 without mutating DB.
    rc_before = cli_main(["--root", str(home), "doctor"])
    rep_before = json.loads(capsys.readouterr().out)
    assert rc_before == 0
    assert rep_before["status"] == "warn"
    assert rep_before["checks"]["db_schema"]["current_version"] == 1
    assert rep_before["checks"]["db_schema"]["expected_version"] == CURRENT_DB_SCHEMA_VERSION

    # Upcast all v1 Vault records cleanly to v2 with pinned=False default.
    snap = load_vault_state(cfg)
    assert snap.warnings == []
    assert snap.events["evt_v1_001"][0].schema_version == SCHEMA_VERSION
    assert snap.events["evt_v1_001"][0].pinned is False
    assert snap.facts["fct_v1_snap"][0].schema_version == SCHEMA_VERSION
    assert snap.facts["fct_v1_snap"][0].pinned is False
    assert snap.procedural_rules["prc_v1_001"][0].schema_version == SCHEMA_VERSION
    assert snap.procedural_rules["prc_v1_001"][0].pinned is False

    # Initialize upgrades SQLite v1 -> v2 in place and preserves existing rows & usage telemetry.
    store = MemoryStore(cfg)
    store.initialize()

    conn = store.connect_readonly()
    try:
        assert get_db_schema_version(conn) == CURRENT_DB_SCHEMA_VERSION
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(items)").fetchall()}
        assert {"pinned", "confidence", "archived_at"}.issubset(cols)
        idx_names = {
            str(r["name"]) for r in conn.execute("PRAGMA index_list(items)").fetchall()
        }
        assert "idx_items_pinned" in idx_names
    finally:
        conn.close()

    item = store.get_item("fct_v1_snap")
    assert item is not None
    assert item["pinned"] is False
    assert item["archived_at"] is None
    assert store.get_usage_stats(["fct_v1_snap"])["fct_v1_snap"]["hit_count"] == 3

    # Rebuild populates confidence from Vault facts cleanly while retaining item_usage.
    store.rebuild(preserve_vectors=True)
    rebuilt = store.get_item("fct_v1_snap")
    assert rebuilt is not None
    assert rebuilt["confidence"] == pytest.approx(0.72)
    assert store.get_usage_stats(["fct_v1_snap"])["fct_v1_snap"]["hit_count"] == 3


def _create_legacy_v2_db(db_path: Path) -> None:
    """Create a v2 SQLite snapshot: user_version=2, has v2 archival cols, lacks v3 scope/validity cols."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE items (
                id TEXT PRIMARY KEY,
                layer TEXT NOT NULL,
                source_agent TEXT NOT NULL,
                source_ref TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                l0_summary TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'raw',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                supersedes_id TEXT,
                content_hash TEXT NOT NULL,
                trust_level TEXT NOT NULL DEFAULT 'untrusted_memory',
                local_only INTEGER NOT NULL DEFAULT 0,
                pinned INTEGER NOT NULL DEFAULT 0,
                confidence REAL,
                archived_at TEXT
            );
            CREATE INDEX idx_items_pinned ON items(pinned);
            CREATE TABLE chunks (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                item_id TEXT NOT NULL,
                chunk_idx INTEGER NOT NULL,
                raw_text TEXT NOT NULL,
                segmented_text TEXT NOT NULL,
                token_est INTEGER NOT NULL,
                chunk_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE embed_models (
                fingerprint TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                table_name TEXT UNIQUE NOT NULL,
                model_id TEXT NOT NULL,
                target_dim INTEGER NOT NULL,
                supports_mrl INTEGER NOT NULL,
                normalized INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );
            CREATE TABLE chunk_embeddings (
                chunk_rowid INTEGER NOT NULL,
                fingerprint TEXT NOT NULL,
                chunk_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (chunk_rowid, fingerprint)
            );
            CREATE TABLE pending_embed (
                chunk_rowid INTEGER NOT NULL,
                fingerprint TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                queued_at TEXT NOT NULL,
                PRIMARY KEY (chunk_rowid, fingerprint)
            );
            CREATE TABLE item_usage (
                item_id TEXT PRIMARY KEY,
                hit_count INTEGER NOT NULL DEFAULT 0,
                last_hit_at TEXT
            );
            INSERT INTO items
                (id, layer, source_agent, source_ref, title, l0_summary, tags_json, status,
                 created_at, updated_at, supersedes_id, content_hash, trust_level, local_only, pinned, confidence, archived_at)
            VALUES
                ('fct_v2_snap', 'semantic', 'consolidator', 'semantic/facts.jsonl#L1',
                 'V2 Fact', 'V2 Fact', '["v2"]', 'consolidated',
                 '2026-03-01T00:00:00Z', '2026-03-01T00:00:00Z', NULL, 'h_v2', 'untrusted_memory', 0, 1, 0.88, NULL);
            INSERT INTO chunks
                (item_id, chunk_idx, raw_text, segmented_text, token_est, chunk_hash, created_at)
            VALUES
                ('fct_v2_snap', 0, 'v2 semantic claim body', 'v2 semantic claim body', 6, 'ch_v2', '2026-03-01T00:00:00Z');
            INSERT INTO item_usage (item_id, hit_count, last_hit_at)
            VALUES ('fct_v2_snap', 5, '2026-06-01T00:00:00Z');
            PRAGMA user_version = 2;
            """
        )
        conn.commit()
    finally:
        conn.close()


def test_v2_sqlite_and_vault_snapshot_upgrades_to_v3(tmp_path: Path, capsys) -> None:
    """Verify v2 SQLite snapshot and v2 Vault records upgrade cleanly to v3 without touching _DDL_CORE indexes."""
    from agent_memory.store import _DDL_CORE

    # Iron rule: indexes on migrated columns must live in migration steps, never in _DDL_CORE.
    assert "idx_items_scope" not in _DDL_CORE
    assert "idx_items_validity" not in _DDL_CORE
    assert "idx_items_pinned" not in _DDL_CORE

    home = _make_home(tmp_path)
    cfg = load_config(home, load_dotenv_file=False)
    _create_legacy_v2_db(cfg.paths.db_path)

    cfg.paths.inbox_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.semantic_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.procedural_dir.mkdir(parents=True, exist_ok=True)
    (cfg.paths.inbox_dir / "2026-03-01.jsonl").write_text(
        json.dumps(
            {
                "id": "evt_v2_001",
                "schema_version": 2,
                "layer": "episodic",
                "source_agent": "legacy-v2",
                "title": "V2 Event",
                "content": "Event written under schema v2 without scope key.",
                "tags": ["v2"],
                "created_at": "2026-03-01T00:00:00Z",
                "content_hash": "hash_evt_v2",
                "local_only": False,
                "pinned": True,
                "metadata": {},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (cfg.paths.semantic_dir / "facts.jsonl").write_text(
        json.dumps(
            {
                "id": "fct_v2_snap",
                "schema_version": 2,
                "topic_slug": "v2-topic",
                "title": "V2 Fact",
                "claim": "Fact written under schema v2 without scope/validity keys.",
                "l0_summary": "V2 Fact",
                "l1_outline": [],
                "tags": ["v2"],
                "source_ids": ["evt_v2_001"],
                "confidence": 0.88,
                "status": "active",
                "supersedes_id": None,
                "conflict_with_ids": [],
                "created_at": "2026-03-01T00:00:00Z",
                "updated_at": "2026-03-01T00:00:00Z",
                "content_hash": "hash_fct_v2",
                "local_only": False,
                "pinned": True,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (cfg.paths.procedural_dir / "v2-rule.md").write_text(
        "---\n"
        "id: prc_v2_001\n"
        "schema_version: 2\n"
        "slug: v2-rule\n"
        "title: V2 Rule\n"
        "tags: [v2]\n"
        "source_ids: []\n"
        "approved_by: user\n"
        "approved_review_id: null\n"
        "created_at: '2026-03-01T00:00:00Z'\n"
        "updated_at: '2026-03-01T00:00:00Z'\n"
        "content_hash: hash_prc_v2\n"
        "local_only: false\n"
        "pinned: false\n"
        "---\n\n# V2 Rule\n\nProcedural rule from v2.\n",
        encoding="utf-8",
    )

    # Read-only doctor detects user_version=2 behind expected=3 without mutating DB or creating dirs.
    rc_before = cli_main(["--root", str(home), "doctor"])
    rep_before = json.loads(capsys.readouterr().out)
    assert rc_before == 0
    assert rep_before["status"] == "warn"
    assert rep_before["checks"]["db_schema"]["current_version"] == 2
    assert rep_before["checks"]["db_schema"]["expected_version"] == CURRENT_DB_SCHEMA_VERSION

    conn_check = sqlite3.connect(str(cfg.paths.db_path))
    try:
        assert get_db_schema_version(conn_check) == 2
    finally:
        conn_check.close()

    # Upcast v2 Vault records to v3 cleanly.
    snap = load_vault_state(cfg, create_dirs=False)
    assert snap.warnings == []
    assert snap.events["evt_v2_001"][0].schema_version == SCHEMA_VERSION
    assert snap.events["evt_v2_001"][0].scope == "global"
    assert snap.facts["fct_v2_snap"][0].schema_version == SCHEMA_VERSION
    assert snap.facts["fct_v2_snap"][0].scope == "global"
    assert snap.facts["fct_v2_snap"][0].valid_from is None
    assert snap.facts["fct_v2_snap"][0].valid_to is None
    assert snap.procedural_rules["prc_v2_001"][0].schema_version == SCHEMA_VERSION
    assert snap.procedural_rules["prc_v2_001"][0].scope == "global"

    # Initialize upgrades SQLite v2 -> v3 in place, preserving existing rows and usage telemetry.
    store = MemoryStore(cfg)
    store.initialize()

    conn = store.connect_readonly()
    try:
        assert get_db_schema_version(conn) == CURRENT_DB_SCHEMA_VERSION
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(items)").fetchall()}
        assert {"scope", "valid_from", "valid_to"}.issubset(cols)
        idx_names = {
            str(r["name"]) for r in conn.execute("PRAGMA index_list(items)").fetchall()
        }
        assert "idx_items_scope" in idx_names
        assert "idx_items_validity" in idx_names
    finally:
        conn.close()

    item = store.get_item("fct_v2_snap")
    assert item is not None
    assert item["scope"] == "global"
    assert item["valid_from"] is None
    assert item["valid_to"] is None
    assert item["pinned"] is True
    assert store.get_usage_stats(["fct_v2_snap"])["fct_v2_snap"]["hit_count"] == 5

    # Rebuild preserves all v3 columns and usage telemetry.
    store.rebuild(preserve_vectors=True)
    rebuilt = store.get_item("fct_v2_snap")
    assert rebuilt is not None
    assert rebuilt["scope"] == "global"
    assert rebuilt["pinned"] is True
    assert store.get_usage_stats(["fct_v2_snap"])["fct_v2_snap"]["hit_count"] == 5
