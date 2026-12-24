"""Tests for low-frequency anti-bloat maintenance gate, VACUUM safety, and local_only persistence hardening."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_memory.cli import main as cli_main
from agent_memory.config import AppConfig, load_config
from agent_memory.consolidator import (
    ConsolidationLLMOutput,
    ProposedFactPayload,
    ProposedReviewPayload,
    run_consolidation,
)
from agent_memory.git_vault import ensure_vault_git_repo
from agent_memory.locking import acquire_maintenance_lock, acquire_vault_lock
from agent_memory.maintenance import is_maintenance_due
from agent_memory.power import PowerState
from agent_memory.schema import (
    MemoryEvent,
    MemoryItem,
    SemanticFact,
    trust_level_for_layer,
    utc_now_iso,
)
from agent_memory.service import MemoryService
from agent_memory.store import MemoryStore, VectorDimensionMismatchError
from agent_memory.tick import run_tick
from agent_memory.vault_io import append_inbox_event, append_semantic_fact


def _make_cfg(tmp_path: Path, *, auto_commit: bool = False) -> AppConfig:
    home = tmp_path / "mem_home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(
        f"[vault_git]\nauto_commit = {'true' if auto_commit else 'false'}\n",
        encoding="utf-8",
    )
    return load_config(home, load_dotenv_file=False)


def _ac_power() -> PowerState:
    return PowerState(on_ac=True, battery_percent=100, idle_seconds=900.0, session_interactive=True)


def _battery_power() -> PowerState:
    return PowerState(on_ac=False, battery_percent=65, idle_seconds=900.0, session_interactive=True)


def _unknown_power() -> PowerState:
    return PowerState(on_ac=None, battery_percent=None, idle_seconds=None, session_interactive=False)


def test_config_defaults_archival_auto_in_tick_and_maintenance(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text("[triggers]\nbacklog_threshold = 20\n", encoding="utf-8")
    cfg = load_config(tmp_path, load_dotenv_file=False)

    assert cfg.archival.auto_in_tick is True
    assert cfg.maintenance.enabled is True
    assert cfg.maintenance.check_interval_days == 7.0
    assert cfg.maintenance.vacuum_interval_days == 30.0
    assert cfg.maintenance.git_gc_loose_objects_threshold == 300
    assert cfg.maintenance.wal_checkpoint_min_mb == 8.0
    assert cfg.maintenance.vacuum_min_freelist_ratio == 0.20
    assert cfg.maintenance.vacuum_min_reclaimable_mb == 8.0
    assert cfg.maintenance.vacuum_min_free_disk_ratio == 2.5
    assert cfg.maintenance.vacuum_min_free_disk_mb == 128.0
    assert cfg.maintenance.vacuum_require_ac is True
    assert cfg.maintenance.git_gc_skip_on_battery is True


def test_maintenance_cadence_state_persistence_and_corrupt_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agent_memory.maintenance.get_power_state", _ac_power)
    cfg = _make_cfg(tmp_path)
    svc = MemoryService(cfg)

    t0 = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert is_maintenance_due(cfg, now=t0) is True

    rep1 = svc.maintain(now=t0)
    assert rep1.status == "noop"
    assert rep1.actions_taken == []
    assert (cfg.paths.cache_dir / "maintenance_state.json").is_file()

    # Immediate follow-up is cooled down for 7 days.
    t1 = t0 + timedelta(days=2)
    assert is_maintenance_due(cfg, now=t1) is False
    rep2 = svc.maintain(now=t1)
    assert rep2.status == "not_due"

    # After 7 days, due again.
    t2 = t0 + timedelta(days=7, minutes=1)
    assert is_maintenance_due(cfg, now=t2) is True

    # Corrupt maintenance_state.json degrades safely without raising.
    (cfg.paths.cache_dir / "maintenance_state.json").write_text("{broken-json", encoding="utf-8")
    assert is_maintenance_due(cfg, now=t1) is True
    rep3 = svc.maintain(now=t1)
    assert rep3.status == "noop"


def test_tick_runs_weekly_archival_by_default_and_cools_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agent_memory.maintenance.get_power_state", _ac_power)
    cfg = _make_cfg(tmp_path)
    svc = MemoryService(cfg)

    old_ts = (datetime.now(timezone.utc) - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    # Seed one old unpinned episodic item and one old pinned episodic item.
    with acquire_vault_lock(cfg.paths.locks_dir):
        ev_cold = MemoryEvent(
            layer="episodic",
            source_agent="test",
            title="Old cold note",
            content="Very old zero-hit note eligible for archival.",
            created_at=old_ts,
            pinned=False,
        )
        ref_cold = append_inbox_event(cfg, ev_cold)
        ev_pin = MemoryEvent(
            layer="episodic",
            source_agent="test",
            title="Old pinned note",
            content="Pinned note must stay immune to automatic archival.",
            created_at=old_ts,
            pinned=True,
        )
        ref_pin = append_inbox_event(cfg, ev_pin)

    for ev, ref in ((ev_cold, ref_cold), (ev_pin, ref_pin)):
        item = MemoryItem(
            id=ev.id,
            layer="episodic",
            source_agent=ev.source_agent,
            source_ref=ref,
            title=ev.title,
            l0_summary=ev.title,
            tags=[],
            status="consolidated",
            created_at=ev.created_at,
            updated_at=ev.created_at,
            supersedes_id=None,
            content_hash=ev.content_hash,
            trust_level=trust_level_for_layer("episodic"),
            pinned=ev.pinned,
        )
        svc.store.upsert_item(item, ev.content, queue_fingerprints=[])

    # Run tick with zero pending embeds and zero raw inbox events -> maintenance runs weekly archival.
    res1 = run_tick(cfg)
    assert res1.ran is True
    assert res1.trigger_reason == "maintenance"
    assert res1.maintenance_status == "ran"
    assert "archival" in res1.maintenance_actions

    cold_after = svc.store.get_item(ev_cold.id)
    pin_after = svc.store.get_item(ev_pin.id)
    assert cold_after is not None and cold_after["status"] == "archived"
    assert pin_after is not None and pin_after["status"] == "consolidated"

    # Next tick immediately afterwards exits fast with no_work.
    res2 = run_tick(cfg)
    assert res2.ran is False
    assert res2.skipped_reason == "no_work"


def test_vault_git_gc_threshold_and_battery_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path, auto_commit=True)
    with acquire_vault_lock(cfg.paths.locks_dir):
        ensure_vault_git_repo(cfg)
    svc = MemoryService(cfg)
    svc.write_memory("Git gc test record", title="GitGC", allow_embed_inline=False)

    # Lower loose object threshold to 1 so git gc would normally trigger.
    cfg_low = replace(
        cfg,
        archival=replace(cfg.archival, auto_in_tick=False),
        maintenance=replace(cfg.maintenance, git_gc_loose_objects_threshold=1),
    )
    svc_low = MemoryService(cfg_low)

    # On battery: git gc must be skipped.
    monkeypatch.setattr("agent_memory.maintenance.get_power_state", _battery_power)
    rep_bat = svc_low.maintain(force=False, respect_power=True)
    assert rep_bat.git_gc["ran"] is False
    assert rep_bat.git_gc["skipped_reason"] == "on_battery"

    # On AC: git gc runs cleanly when threshold is met.
    monkeypatch.setattr("agent_memory.maintenance.get_power_state", _ac_power)
    rep_ac = svc_low.maintain(force=True, respect_power=True)
    assert rep_ac.git_gc["ran"] is True
    assert "git_gc" in rep_ac.actions_taken
    assert rep_ac.state_after["last_git_gc_at"] is not None


def _create_freelist_bloat(store: MemoryStore, *, rows: int = 800) -> dict[str, int]:
    """Create deterministic SQLite freelist pages and WAL frames for testing compaction."""
    conn = store.connect()
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS _test_bloat (id INTEGER PRIMARY KEY, payload TEXT)")
        payload = "X" * 4096
        conn.execute("BEGIN")
        conn.executemany(
            "INSERT INTO _test_bloat (payload) VALUES (?)",
            [(payload,) for _ in range(rows)],
        )
        conn.execute("COMMIT")
        # Flush to main DB file, then delete rows so pages move onto SQLite freelist.
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("BEGIN")
        conn.execute("DELETE FROM _test_bloat")
        conn.execute("DROP TABLE _test_bloat")
        conn.execute("COMMIT")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        pc = int(conn.execute("PRAGMA page_count").fetchone()[0])
        fc = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
        return {"page_count": pc, "freelist_count": fc}
    finally:
        conn.close()


def test_sqlite_vacuum_power_disk_threshold_and_monthly_interval_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg = replace(
        cfg,
        archival=replace(cfg.archival, auto_in_tick=False),
        maintenance=replace(
            cfg.maintenance,
            vacuum_min_freelist_ratio=0.20,
            vacuum_min_reclaimable_mb=0.5,
            vacuum_min_free_disk_ratio=2.5,
            vacuum_min_free_disk_mb=1.0,
        ),
    )
    svc = MemoryService(cfg)
    bloat = _create_freelist_bloat(svc.store, rows=600)
    assert bloat["freelist_count"] > 0
    assert (bloat["freelist_count"] / bloat["page_count"]) >= 0.20

    t0 = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)

    # 1. Battery power blocks VACUUM.
    monkeypatch.setattr("agent_memory.maintenance.get_power_state", _battery_power)
    rep_bat = svc.maintain(dry_run=True, now=t0)
    assert rep_bat.sqlite["vacuum_due"] is False
    assert rep_bat.sqlite["vacuum_skipped_reason"] == "ac_power_required"

    # 2. Unknown power also blocks VACUUM (strict on_ac is True).
    monkeypatch.setattr("agent_memory.maintenance.get_power_state", _unknown_power)
    rep_unk = svc.maintain(dry_run=True, now=t0)
    assert rep_unk.sqlite["vacuum_due"] is False
    assert rep_unk.sqlite["vacuum_skipped_reason"] == "ac_power_required"

    # 3. Insufficient free disk space blocks VACUUM even when force=True and on AC.
    monkeypatch.setattr("agent_memory.maintenance.get_power_state", _ac_power)
    monkeypatch.setattr(
        "agent_memory.store_maintenance.shutil.disk_usage",
        lambda _p: SimpleNamespace(total=10_000_000, used=9_999_000, free=1000),
    )
    rep_disk = svc.maintain(dry_run=False, force=True, now=t0)
    assert rep_disk.sqlite["vacuum_ran"] is False
    assert rep_disk.sqlite["vacuum_skipped_reason"] == "insufficient_disk_space"
    assert any("disk space" in w.lower() for w in rep_disk.warnings)

    # 4. Restore disk space -> AC + thresholds + disk headroom -> VACUUM executes and reclaims space.
    monkeypatch.setattr(
        "agent_memory.store_maintenance.shutil.disk_usage",
        lambda _p: SimpleNamespace(total=10**11, used=10**10, free=9 * 10**10),
    )
    t1 = t0 + timedelta(days=8)
    rep_vac = svc.maintain(dry_run=False, force=False, now=t1)
    assert rep_vac.status == "ran"
    assert rep_vac.sqlite["vacuum_ran"] is True
    assert "vacuum" in rep_vac.actions_taken
    assert rep_vac.sqlite["after"]["freelist_count"] == 0
    assert rep_vac.sqlite["after"]["db_bytes"] < rep_vac.sqlite["before"]["db_bytes"]
    assert rep_vac.state_after["last_vacuum_at"] is not None

    # 5. Next weekly check (+8 days) must respect 30-day VACUUM cooldown.
    t2 = t1 + timedelta(days=8)
    rep_cool = svc.maintain(dry_run=True, now=t2)
    assert rep_cool.vacuum_interval_due is False
    assert rep_cool.sqlite["vacuum_skipped_reason"] == "interval_not_due"


def test_wal_checkpoint_runs_on_battery_and_non_blocking_lock_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg = replace(
        cfg,
        archival=replace(cfg.archival, auto_in_tick=False),
        maintenance=replace(cfg.maintenance, wal_checkpoint_min_mb=0.001),
    )
    svc = MemoryService(cfg)
    # Keep an idle connection open (like an MCP server) so SQLite retains the -wal file across writes.
    keep_conn = svc.store.connect()
    try:
        svc.write_memory("WAL frame payload " * 100, title="WALTest", allow_embed_inline=False)
        wal_path = Path(f"{cfg.paths.db_path}-wal")
        assert wal_path.is_file() and wal_path.stat().st_size >= 1024

        # Hold maintenance lock in another thread -> non_blocking_lock returns skipped_locked immediately.
        acquired = threading.Event()
        release = threading.Event()

        def _hold() -> None:
            with acquire_maintenance_lock(cfg.paths.locks_dir, timeout_s=2.0):
                acquired.set()
                release.wait(timeout=5.0)

        t = threading.Thread(target=_hold)
        t.start()
        try:
            assert acquired.wait(timeout=2.0)
            rep_locked = svc.maintain(non_blocking_lock=True)
            assert rep_locked.status == "skipped_locked"
        finally:
            release.set()
            t.join(timeout=5.0)

        # WAL checkpoint runs cleanly even on battery power.
        monkeypatch.setattr("agent_memory.maintenance.get_power_state", _battery_power)
        rep_wal = svc.maintain(force=False, respect_power=True)
        assert rep_wal.sqlite["wal_checkpoint_ran"] is True
        assert "wal_checkpoint" in rep_wal.actions_taken
        assert rep_wal.sqlite["after"]["wal_bytes"] == 0
    finally:
        keep_conn.close()


def test_vacuum_sqlite_busy_degrades_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    svc = MemoryService(cfg)

    real_connect = svc.store.connect

    class _BusyConnProxy:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def execute(self, sql: str, *args: object, **kwargs: object) -> object:
            if sql.strip().upper() == "VACUUM":
                raise sqlite3.OperationalError("database is locked")
            return self._inner.execute(sql, *args, **kwargs)  # type: ignore[arg-type]

        def close(self) -> None:
            self._inner.close()

    monkeypatch.setattr(svc.store, "connect", lambda: _BusyConnProxy(real_connect()))
    monkeypatch.setattr("agent_memory.maintenance.get_power_state", _ac_power)

    res = svc.store.compact_storage(run_wal_checkpoint=False, run_vacuum=True, force=True)
    assert res["vacuum_ran"] is False
    assert res["vacuum_busy"] is True
    assert res["vacuum_skipped_reason"] == "db_busy"
    assert any("busy/lock" in w for w in res["warnings"])


def test_cli_maintain_dry_run_strictly_read_only_and_executes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    uninit_root = tmp_path / "fresh_uninit"
    rc = cli_main(["--root", str(uninit_root), "maintain", "--dry-run"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "dry_run"
    assert payload["dry_run"] is True
    # Strict read-only: must not create directories or state files.
    assert not uninit_root.exists()

    init_root = tmp_path / "init_root"
    rc_init = cli_main(["--root", str(init_root), "init"])
    assert rc_init == 0
    capsys.readouterr()

    rc_force = cli_main(
        ["--root", str(init_root), "maintain", "--force", "--ignore-power", "--no-archival"]
    )
    assert rc_force == 0
    out_force = json.loads(capsys.readouterr().out)
    assert out_force["status"] == "ran"
    assert "wal_checkpoint" in out_force["actions_taken"]
    assert "vacuum" in out_force["actions_taken"]
    assert (init_root / "cache" / "maintenance_state.json").is_file()


def test_store_persistence_boundary_blocks_local_only_from_primary(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    store = MemoryStore(cfg)
    store.initialize()

    prim_fp = cfg.primary_embed.to_fingerprint()
    fb_fp = cfg.fallback_embed.to_fingerprint()

    now = utc_now_iso()
    item = MemoryItem(
        id="evt_priv_guard_01",
        layer="episodic",
        source_agent="adversarial-caller",
        source_ref="inbox/2026-12-24.jsonl#L1",
        title="Private Guard",
        l0_summary="Private Guard",
        tags=["privacy"],
        status="raw",
        created_at=now,
        updated_at=now,
        supersedes_id=None,
        content_hash="hash_priv_guard_01",
        trust_level="untrusted_memory",
        local_only=True,
    )
    # Even if a buggy caller passes BOTH primary and fallback fingerprints, store must strip primary.
    rowids = store.upsert_item(
        item,
        "Strict private secret token must never enter primary cloud queues.",
        queue_fingerprints=[prim_fp.fingerprint_id, fb_fp.fingerprint_id],
    )
    assert len(rowids) == 1
    rid = rowids[0]
    fetched = store.get_item(item.id)
    assert fetched is not None
    chunk_hash = str(fetched["chunks"][0]["chunk_hash"])

    # Direct primary vector writes (single & batch) must refuse local_only chunks.
    prim_vec = [0.01] * prim_fp.target_dim
    store.upsert_chunk_vector(rid, chunk_hash, prim_fp, "primary", prim_vec)
    written = store.upsert_chunk_vectors_batch([(rid, chunk_hash, prim_vec)], prim_fp, "primary")
    assert written == 0

    health = store.inspect_health()
    assert health["local_only_isolation"]["ok"] is True
    assert health["local_only_isolation"]["leak_total"] == 0
    assert health["pending_embed"]["active_by_role"].get("primary", 0) == 0
    assert health["pending_embed"]["active_by_role"].get("offline_fallback", 0) == 1


def test_consolidator_phase3_cannot_supersede_or_leak_local_only_fact(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    svc = MemoryService(cfg)

    with acquire_vault_lock(cfg.paths.locks_dir):
        priv_fact = SemanticFact(
            topic_slug="private-notes",
            title="Private Family Note",
            claim="Sensitive personal relationship fact kept strictly local.",
            l0_summary="Private Family Note",
            tags=["privacy"],
            source_ids=["evt_priv_src"],
            confidence=0.95,
            local_only=True,
        )
        ref = append_semantic_fact(cfg, priv_fact)

    priv_item = MemoryItem(
        id=priv_fact.id,
        layer="semantic",
        source_agent="user",
        source_ref=ref,
        title=priv_fact.title,
        l0_summary=priv_fact.l0_summary,
        tags=priv_fact.tags,
        status="consolidated",
        created_at=priv_fact.created_at,
        updated_at=priv_fact.updated_at,
        supersedes_id=None,
        content_hash=priv_fact.content_hash,
        trust_level="untrusted_memory",
        local_only=True,
        confidence=priv_fact.confidence,
    )
    svc.store.upsert_item(priv_item, priv_fact.claim)

    pub_res = svc.write_memory(
        "Public note about project build conventions.",
        layer="episodic",
        title="Build Note",
        allow_embed_inline=False,
        local_only=False,
    )

    # Adversarial LLM output tries to reference the local_only fact in supersedes_id & conflict_with_ids.
    llm_override = ConsolidationLLMOutput(
        facts=[
            ProposedFactPayload(
                topic_slug="build",
                title="Public Build Fact",
                claim="Use pytest for all verification.",
                l0_summary="Use pytest",
                source_ids=[str(pub_res["id"])],
                confidence=0.95,
                supersedes_id=priv_fact.id,
                conflict_with_ids=[priv_fact.id],
            )
        ],
        review_proposals=[],
    )

    rep = run_consolidation(cfg, svc.store, dry_run=False, llm_output_override=llm_override)
    assert rep.status == "succeeded"
    assert rep.facts_written == 1
    assert any("local_only" in w for w in rep.warnings)

    # Private fact must remain active/consolidated and have zero primary leakage.
    priv_after = svc.store.get_item(priv_fact.id)
    assert priv_after is not None
    assert priv_after["status"] == "consolidated"
    assert priv_after["local_only"] is True
    health = svc.store.inspect_health()
    assert health["local_only_isolation"]["leak_total"] == 0


def test_vector_stats_ignores_orphan_embed_models(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    store = MemoryStore(cfg)
    store.initialize()

    now = utc_now_iso()
    item = MemoryItem(
        id="evt_vstats_01",
        layer="episodic",
        source_agent="test",
        source_ref="inbox/2026-12-24.jsonl#L1",
        title="Stats Test",
        l0_summary="Stats Test",
        tags=[],
        status="raw",
        created_at=now,
        updated_at=now,
        supersedes_id=None,
        content_hash="hash_vstats_01",
        trust_level="untrusted_memory",
    )
    rowids = store.upsert_item(item, "Vector stats active-model test content.")
    fetched = store.get_item(item.id)
    assert fetched is not None
    chunk_hash = str(fetched["chunks"][0]["chunk_hash"])
    prim_fp = cfg.primary_embed.to_fingerprint()
    store.upsert_chunk_vector(rowids[0], chunk_hash, prim_fp, "primary", [0.1] * prim_fp.target_dim)

    # Inject an orphan primary model row with zero embeddings that would previously overwrite active stats.
    conn = store.connect()
    try:
        conn.execute(
            """
            INSERT INTO embed_models
                (fingerprint, role, table_name, model_id, target_dim, supports_mrl, normalized, created_at)
            VALUES ('zzz_orphan_fp', 'primary', 'vec_p_deadbeefcafe', 'old-model', 128, 0, 1, '2026-01-01T00:00:00Z')
            """
        )
    finally:
        conn.close()

    pending_by_role, coverage_by_role, total_items, total_chunks = store.vector_stats()
    assert total_items == 1
    assert total_chunks == 1
    assert pending_by_role["primary"] == 0
    assert coverage_by_role["primary"] == 1.0


def test_role_fingerprint_mismatch_blocks_local_only_vector_write(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    store = MemoryStore(cfg)
    store.initialize()

    now = utc_now_iso()
    item = MemoryItem(
        id="evt_priv_role_spoof",
        layer="episodic",
        source_agent="adversarial-caller",
        source_ref="inbox/2026-12-24.jsonl#L1",
        title="Role Spoof Guard",
        l0_summary="Role Spoof Guard",
        tags=["privacy"],
        status="raw",
        created_at=now,
        updated_at=now,
        supersedes_id=None,
        content_hash="hash_priv_role_spoof",
        trust_level="untrusted_memory",
        local_only=True,
    )
    rowids = store.upsert_item(item, "Secret payload must never bypass primary check via spoofed role.")
    fetched = store.get_item(item.id)
    assert fetched is not None
    chunk_hash = str(fetched["chunks"][0]["chunk_hash"])
    prim_fp = cfg.primary_embed.to_fingerprint()
    vec = [0.02] * prim_fp.target_dim

    with pytest.raises(VectorDimensionMismatchError):
        store.upsert_chunk_vector(rowids[0], chunk_hash, prim_fp, "offline_fallback", vec)
    with pytest.raises(VectorDimensionMismatchError):
        store.upsert_chunk_vectors_batch([(rowids[0], chunk_hash, vec)], prim_fp, "offline_fallback")

    health = store.inspect_health()
    assert health["local_only_isolation"]["leak_total"] == 0
    assert health["orphan_vector_spaces"]["orphan_total"] == 0


def test_wal_checkpoint_busy_sets_short_retry_without_weekly_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg = replace(
        cfg,
        archival=replace(cfg.archival, auto_in_tick=False),
        maintenance=replace(cfg.maintenance, wal_checkpoint_min_mb=0.001),
    )
    svc = MemoryService(cfg)
    monkeypatch.setattr("agent_memory.maintenance.get_power_state", _battery_power)

    # Open a real reader transaction BEFORE writing so SQLite cannot truncate WAL frames.
    reader = svc.store.connect()
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM items").fetchone()

        svc.write_memory("WAL blocked frame payload " * 120, title="WALBlocked", allow_embed_inline=False)
        t0 = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
        rep = svc.maintain(force=False, respect_power=True, now=t0)

        assert rep.status == "deferred_retry"
        assert rep.sqlite["wal_checkpoint_ran"] is False
        assert rep.sqlite["wal_checkpoint_busy"] is True
        assert rep.sqlite["wal_skipped_reason"] == "wal_busy"
        assert rep.state_after["last_wal_checkpoint_at"] is None
        assert rep.state_after["last_check_at"] is None
        assert rep.state_after["next_retry_after"] is not None

        # Short retry window: still cooled down after 1 hour, due again after 7 hours (not 7 days!).
        assert is_maintenance_due(cfg, now=t0 + timedelta(hours=1)) is False
        assert is_maintenance_due(cfg, now=t0 + timedelta(hours=7)) is True
    finally:
        reader.execute("ROLLBACK")
        reader.close()

    # Once the reader finishes, the retry succeeds and clears next_retry_after.
    t_retry = datetime(2026, 12, 1, 7, 0, 0, tzinfo=timezone.utc)
    rep_ok = svc.maintain(force=False, respect_power=True, now=t_retry)
    assert rep_ok.status in {"ran", "noop"}
    assert rep_ok.state_after["next_retry_after"] is None
    assert rep_ok.state_after["last_check_at"] is not None


def test_git_gc_timeout_sets_short_retry_without_weekly_suppression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    cfg = _make_cfg(tmp_path, auto_commit=True)
    with acquire_vault_lock(cfg.paths.locks_dir):
        ensure_vault_git_repo(cfg)
    cfg_low = replace(
        cfg,
        archival=replace(cfg.archival, auto_in_tick=False),
        maintenance=replace(cfg.maintenance, git_gc_loose_objects_threshold=0),
    )
    svc = MemoryService(cfg_low)
    monkeypatch.setattr("agent_memory.maintenance.get_power_state", _ac_power)

    orig_run_git = __import__("agent_memory.git_vault", fromlist=["_run_git"])._run_git

    def _timeout_gc(vault_dir: Path, args: list[str], **kwargs: object) -> object:
        if args and args[0] == "gc":
            raise subprocess.TimeoutExpired(cmd=["git", "gc", "--auto"], timeout=120)
        return orig_run_git(vault_dir, args, **kwargs)

    monkeypatch.setattr("agent_memory.git_vault._run_git", _timeout_gc)
    t0 = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    rep = svc.maintain(force=False, respect_power=True, now=t0)
    assert rep.status == "deferred_retry"
    assert rep.git_gc["ran"] is False
    assert rep.git_gc["skipped_reason"] == "timeout"
    assert rep.state_after["last_check_at"] is None
    assert rep.state_after["next_retry_after"] is not None
    assert is_maintenance_due(cfg_low, now=t0 + timedelta(hours=7)) is True


def test_consolidator_phase3_preserves_flipped_local_only_draft_and_rejects_private_review_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    svc = MemoryService(cfg)

    pub_ev = svc.write_memory(
        "Public event ready for consolidation.",
        layer="episodic",
        title="Public Event",
        allow_embed_inline=False,
        local_only=False,
    )
    draft_res = svc.write_memory(
        "Draft that will become local_only mid-consolidation.",
        layer="working",
        title="Mutable Draft",
        allow_embed_inline=False,
        local_only=False,
    )
    draft_id = str(draft_res["id"])

    with acquire_vault_lock(cfg.paths.locks_dir):
        priv_fact = SemanticFact(
            topic_slug="priv",
            title="Private Target",
            claim="Private fact that review proposals must not reference.",
            l0_summary="Private Target",
            source_ids=["evt_seed"],
            confidence=0.95,
            local_only=True,
        )
        append_semantic_fact(cfg, priv_fact)

    # Simulate Phase 2 LLM call during which the working draft flips to local_only=True on disk.
    def _fake_llm(_cfg: AppConfig, _sys: str, _usr: str, *, client: object = None) -> ConsolidationLLMOutput:
        draft_path = cfg.paths.working_dir / f"{draft_id}.json"
        raw_obj = json.loads(draft_path.read_text(encoding="utf-8"))
        raw_obj["local_only"] = True
        draft_path.write_text(json.dumps(raw_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return ConsolidationLLMOutput(
            facts=[
                ProposedFactPayload(
                    topic_slug="ops",
                    title="Fact From Flipped Draft Only",
                    claim="Should be rejected because flipped draft is no longer valid public input.",
                    l0_summary="Rejected draft fact",
                    source_ids=[draft_id],
                    confidence=0.95,
                ),
                ProposedFactPayload(
                    topic_slug="ops",
                    title="Valid Public Fact",
                    claim="Public fact cited from public episodic event.",
                    l0_summary="Valid Public Fact",
                    source_ids=[str(pub_ev["id"])],
                    confidence=0.95,
                ),
            ],
            review_proposals=[
                ProposedReviewPayload(
                    action_type="update_procedural",
                    target_item_id=priv_fact.id,
                    proposed_slug="bad-proposal",
                    proposed_title="Targets Private Fact",
                    proposed_content="Should be rejected due to private target_item_id.",
                    evidence_ids=[str(pub_ev["id"])],
                    reason="Adversarial target test",
                )
            ],
        )

    monkeypatch.setattr("agent_memory.consolidator._call_consolidator_llm", _fake_llm)
    rep = run_consolidation(cfg, svc.store, dry_run=False)
    assert rep.status == "succeeded"
    assert rep.facts_written == 1
    assert rep.working_cleared == 0
    assert rep.review_created == 0
    assert any("targeting local_only item" in w for w in rep.warnings)
    # The flipped local_only draft must NOT have been deleted from vault/working or SQLite.
    assert (cfg.paths.working_dir / f"{draft_id}.json").is_file()
    assert svc.store.get_item(draft_id) is not None

