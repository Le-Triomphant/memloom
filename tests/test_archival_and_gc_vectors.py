"""Tests for cold-zone archival/decay, lifecycle pin/archive, and gc-vectors garbage collection."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import pytest

from agent_memory.cli import main as cli_main
from agent_memory.config import AppConfig, load_config
from agent_memory.embedder.base import Embedder
from agent_memory.embedder.router import EmbedderRouter
from agent_memory.locking import acquire_vault_lock
from agent_memory.mcp_server import build_mcp_server, get_mcp_tools_schema_summary
from agent_memory.migrations import CURRENT_DB_SCHEMA_VERSION, get_db_schema_version
from agent_memory.schema import (
    EmbeddingFingerprint,
    LifecycleEvent,
    MemoryEvent,
    MemoryItem,
    SemanticFact,
    SettlementRecord,
    trust_level_for_layer,
)
from agent_memory.service import MemoryService
from agent_memory.store import MemoryStore, pack_vector
from agent_memory.vault_io import (
    append_episodic_archive,
    append_inbox_event,
    append_lifecycle_event,
    append_semantic_fact,
    append_settlement,
    load_vault_state,
)


def _det_vec(text: str, dim: int) -> list[float]:
    raw: list[float] = []
    seed = text.encode("utf-8")
    i = 0
    while len(raw) < dim:
        h = hashlib.sha256(seed + i.to_bytes(4, "little")).digest()
        for b in h:
            if len(raw) >= dim:
                break
            raw.append((b / 127.5) - 1.0)
        i += 1
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]


class _FakeEmbedder(Embedder):
    def __init__(self, fp: EmbeddingFingerprint) -> None:
        self.fingerprint = fp
        self.calls: list[list[str]] = []

    def is_available(self) -> bool:
        return True

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        self.calls.append(list(texts))
        return [_det_vec(t, self.fingerprint.target_dim) for t in texts]


def _make_env(
    tmp_path: Path,
    extra_toml: str = "",
) -> tuple[Path, AppConfig, MemoryStore, _FakeEmbedder, _FakeEmbedder, MemoryService]:
    home = tmp_path / "mem_home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(
        "[vault_git]\nauto_commit = false\n" + extra_toml,
        encoding="utf-8",
    )
    cfg = load_config(home, load_dotenv_file=False)
    store = MemoryStore(cfg)
    store.initialize()
    prim = _FakeEmbedder(cfg.primary_embed.to_fingerprint())
    fb = _FakeEmbedder(cfg.fallback_embed.to_fingerprint())
    router = EmbedderRouter(cfg, store, primary=prim, fallback=fb)
    svc = MemoryService(cfg, store=store, router=router)
    return home, cfg, store, prim, fb, svc


def _iso_days_ago(now: datetime, days: float) -> str:
    return (now - timedelta(days=days)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _seed_semantic_fact(
    cfg: AppConfig,
    store: MemoryStore,
    router: EmbedderRouter,
    *,
    fact_id: str,
    title: str,
    claim: str,
    confidence: float,
    created_at: str,
    status: str = "active",
    pinned: bool = False,
    topic_slug: str = "archival-topic",
) -> str:
    fact = SemanticFact(
        id=fact_id,
        topic_slug=topic_slug,
        title=title,
        claim=claim,
        l0_summary=title,
        tags=["archival-test"],
        source_ids=["evt_src_1"],
        confidence=confidence,
        status=status,  # type: ignore[arg-type]
        created_at=created_at,
        updated_at=created_at,
        pinned=pinned,
    )
    with acquire_vault_lock(cfg.paths.locks_dir):
        ref = append_semantic_fact(cfg, fact)
    item_status = "superseded" if status == "superseded" else "consolidated"
    item = MemoryItem(
        id=fact.id,
        layer="semantic",
        source_agent="consolidator",
        source_ref=ref,
        title=fact.title,
        l0_summary=fact.l0_summary,
        tags=fact.tags,
        status=item_status,  # type: ignore[arg-type]
        created_at=created_at,
        updated_at=created_at,
        supersedes_id=None,
        content_hash=fact.content_hash,
        trust_level=trust_level_for_layer("semantic"),
        local_only=False,
        pinned=pinned,
        confidence=confidence,
    )
    rowids = store.upsert_item(item, fact.claim)
    router.embed_item_chunks_best_effort(rowids, local_only=False)
    return fact.id


def _seed_episodic_event(
    cfg: AppConfig,
    store: MemoryStore,
    router: EmbedderRouter,
    *,
    event_id: str,
    title: str,
    content: str,
    created_at: str,
    consolidated: bool,
    pinned: bool = False,
) -> str:
    ev = MemoryEvent(
        id=event_id,
        layer="episodic",
        source_agent="test",
        title=title,
        content=content,
        tags=["archival-test"],
        created_at=created_at,
        pinned=pinned,
    )
    with acquire_vault_lock(cfg.paths.locks_dir):
        if consolidated:
            ref = append_episodic_archive(cfg, ev)
            append_settlement(
                cfg,
                SettlementRecord(run_id="run_seed", event_id=ev.id, episodic_ref=ref),
            )
            status = "consolidated"
        else:
            ref = append_inbox_event(cfg, ev)
            status = "raw"
    item = MemoryItem(
        id=ev.id,
        layer="episodic",
        source_agent=ev.source_agent,
        source_ref=ref,
        title=ev.title,
        l0_summary=ev.title,
        tags=ev.tags,
        status=status,  # type: ignore[arg-type]
        created_at=created_at,
        updated_at=created_at,
        supersedes_id=None,
        content_hash=ev.content_hash,
        trust_level="untrusted_memory",
        local_only=False,
        pinned=pinned,
    )
    rowids = store.upsert_item(item, ev.content)
    router.embed_item_chunks_best_effort(rowids, local_only=False)
    return ev.id


# ---------------------------------------------------------------------------
# 1. Cold-zone archival, immunity, search visibility, and rebuild durability
# ---------------------------------------------------------------------------


def test_cold_archival_visibility_immunity_and_rebuild_preservation(tmp_path: Path) -> None:
    home, cfg, store, _prim, _fb, svc = _make_env(tmp_path)
    now = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
    old_ts = _iso_days_ago(now, 90)
    recent_ts = _iso_days_ago(now, 10)

    # Eligible cold items:
    cold_sem = _seed_semantic_fact(
        cfg, store, svc.router,
        fact_id="fct_cold_lowconf",
        title="Cold Semantic",
        claim="COLDTOKEN_SEMANTIC_LOWCONF old low confidence note.",
        confidence=0.72,
        created_at=old_ts,
    )
    cold_ep_cons = _seed_episodic_event(
        cfg, store, svc.router,
        event_id="evt_cold_cons",
        title="Cold Consolidated Episodic",
        content="COLDTOKEN_EP_CONS old settled episodic event.",
        created_at=old_ts,
        consolidated=True,
    )
    cold_ep_raw = _seed_episodic_event(
        cfg, store, svc.router,
        event_id="evt_cold_raw",
        title="Cold Raw Episodic",
        content="COLDTOKEN_EP_RAW old raw episodic event.",
        created_at=old_ts,
        consolidated=False,
    )

    # Immune / excluded items:
    high_conf_sem = _seed_semantic_fact(
        cfg, store, svc.router,
        fact_id="fct_keep_highconf",
        title="High Conf Semantic",
        claim="KEEPTOKEN_HIGHCONF old high confidence fact.",
        confidence=0.85,
        created_at=old_ts,
    )
    hit_sem = _seed_semantic_fact(
        cfg, store, svc.router,
        fact_id="fct_keep_hit",
        title="Active Hit Semantic",
        claim="KEEPTOKEN_HIT old low conf but hit recently.",
        confidence=0.65,
        created_at=old_ts,
    )
    store.record_hits([hit_sem], accessed_at=_iso_days_ago(now, 80))

    recent_sem = _seed_semantic_fact(
        cfg, store, svc.router,
        fact_id="fct_keep_recent",
        title="Recent Semantic",
        claim="KEEPTOKEN_RECENT young low confidence fact.",
        confidence=0.65,
        created_at=recent_ts,
    )
    pinned_sem = _seed_semantic_fact(
        cfg, store, svc.router,
        fact_id="fct_keep_pinned",
        title="Pinned Semantic",
        claim="KEEPTOKEN_PINNED old low confidence pinned fact.",
        confidence=0.65,
        created_at=old_ts,
        pinned=True,
    )
    superseded_sem = _seed_semantic_fact(
        cfg, store, svc.router,
        fact_id="fct_superseded",
        title="Superseded Semantic",
        claim="SUPTOKEN_OLD superseded fact must stay hidden even with include_archived.",
        confidence=0.60,
        created_at=old_ts,
        status="superseded",
    )
    proc_res = svc.write_memory(
        "PROCTOKEN_IMMUNE procedural rule must never be archived.",
        layer="procedural",
        title="Immune Procedural Rule",
        topic_hint="immune-rule",
    )
    proc_id = str(proc_res["id"])
    # Backdate procedural rule in SQLite to simulate extreme age.
    conn = store.connect()
    try:
        conn.execute(
            "UPDATE items SET created_at = ?, updated_at = ? WHERE id = ?",
            (old_ts, old_ts, proc_id),
        )
    finally:
        conn.close()

    # 1. Dry-run evaluates exact candidate set without mutating DB or Vault.
    dry = svc.archive_cold(dry_run=True, now=now)
    assert dry.dry_run is True
    assert dry.archived_count == 0
    assert {c["item_id"] for c in dry.candidates} == {cold_sem, cold_ep_cons, cold_ep_raw}
    assert dry.skipped_procedural == 1
    assert dry.skipped_pinned == 1
    assert dry.skipped_superseded == 1
    assert dry.skipped_high_confidence == 1
    assert dry.skipped_active_hits == 1
    assert dry.skipped_recent == 1
    assert not (cfg.paths.system_dir / "lifecycle.jsonl").exists()
    assert store.get_item(cold_sem)["status"] == "consolidated"  # type: ignore[index]

    # Verify include_raw_episodic=False excludes raw episodic.
    dry_no_raw = svc.archive_cold(dry_run=True, include_raw_episodic=False, now=now)
    assert {c["item_id"] for c in dry_no_raw.candidates} == {cold_sem, cold_ep_cons}
    assert dry_no_raw.skipped_raw == 1

    # 2. Execute archival: soft-archives the 3 cold items, never deletes Vault files.
    facts_lines_before = (cfg.paths.semantic_dir / "facts.jsonl").read_text(encoding="utf-8").splitlines()
    rep = svc.archive_cold(dry_run=False, now=now)
    assert rep.archived_count == 3
    assert {c["item_id"] for c in rep.candidates} == {cold_sem, cold_ep_cons, cold_ep_raw}
    assert (cfg.paths.semantic_dir / "facts.jsonl").read_text(encoding="utf-8").splitlines() == facts_lines_before

    for cid in (cold_sem, cold_ep_cons, cold_ep_raw):
        row = store.get_item(cid)
        assert row is not None and row["status"] == "archived" and row["archived_at"] is not None

    for keep_id in (high_conf_sem, hit_sem, recent_sem, pinned_sem, proc_id):
        row = store.get_item(keep_id)
        assert row is not None and row["status"] != "archived"

    # Second run is idempotent (all 3 already archived).
    rep2 = svc.archive_cold(dry_run=False, now=now)
    assert rep2.archived_count == 0
    assert rep2.skipped_already_archived == 3

    # 3. Search visibility: hidden by default in FTS, hybrid, and local; visible with include_archived=True.
    for token, cid in (
        ("COLDTOKEN_SEMANTIC_LOWCONF", cold_sem),
        ("COLDTOKEN_EP_CONS", cold_ep_cons),
        ("COLDTOKEN_EP_RAW", cold_ep_raw),
    ):
        for mode in ("fts", "hybrid", "local"):
            default_res = svc.search_memory(token, mode=mode, record_usage=False)
            assert all(h.item_id != cid for h in default_res.hits), f"{cid} leaked in default {mode} search"

            explicit_res = svc.search_memory(token, mode=mode, include_archived=True, record_usage=False)
            matched = [h for h in explicit_res.hits if h.item_id == cid]
            assert matched, f"{cid} missing from include_archived=True {mode} search"
            assert matched[0].status == "archived"

    # Superseded fact stays excluded even with include_archived=True.
    sup_res = svc.search_memory("SUPTOKEN_OLD", mode="hybrid", include_archived=True, record_usage=False)
    assert all(h.item_id != superseded_sem for h in sup_res.hits)

    # Procedural & pinned remain visible in default search.
    assert any(
        h.item_id == proc_id
        for h in svc.search_memory("PROCTOKEN_IMMUNE", mode="hybrid", record_usage=False).hits
    )
    pinned_hits = [
        h
        for h in svc.search_memory("KEEPTOKEN_PINNED", mode="hybrid", record_usage=False).hits
        if h.item_id == pinned_sem
    ]
    assert pinned_hits and pinned_hits[0].pinned is True

    # 4. rebuild() preserves archived status, archived_at, pinned, confidence, and item_usage.
    for preserve_vectors in (True, False):
        svc.rebuild(preserve_vectors=preserve_vectors)
        svc.drain_embeddings(respect_power=False)
        for cid in (cold_sem, cold_ep_cons, cold_ep_raw):
            rebuilt = store.get_item(cid)
            assert rebuilt is not None
            assert rebuilt["status"] == "archived"
            assert rebuilt["archived_at"] is not None
            assert all(
                h.item_id != cid
                for h in svc.search_memory("COLDTOKEN", mode="fts", record_usage=False).hits
            )
            assert any(
                h.item_id == cid
                for h in svc.search_memory("COLDTOKEN", mode="fts", include_archived=True, record_usage=False).hits
            )
        assert store.get_item(pinned_sem)["pinned"] is True  # type: ignore[index]
        assert store.get_item(proc_id)["status"] == "consolidated"  # type: ignore[index]
        assert store.get_usage_stats([hit_sem])[hit_sem]["hit_count"] == 1

    # 5. Unarchive restores natural status (raw for inbox episodic, consolidated for settled/semantic).
    u_raw = svc.set_lifecycle(cold_ep_raw, "unarchive", reason="needed again")
    assert u_raw["changed"] is True and u_raw["status"] == "raw" and u_raw["archived_at"] is None
    u_cons = svc.set_lifecycle(cold_ep_cons, "unarchive")
    assert u_cons["changed"] is True and u_cons["status"] == "consolidated"
    u_sem = svc.set_lifecycle(cold_sem, "unarchive")
    assert u_sem["changed"] is True and u_sem["status"] == "consolidated"

    svc.rebuild(preserve_vectors=True)
    assert store.get_item(cold_ep_raw)["status"] == "raw"  # type: ignore[index]
    assert store.get_item(cold_ep_cons)["status"] == "consolidated"  # type: ignore[index]
    assert store.get_item(cold_sem)["status"] == "consolidated"  # type: ignore[index]


def test_procedural_and_pinned_hard_immunity_and_manual_lifecycle(tmp_path: Path) -> None:
    home, cfg, store, _prim, _fb, svc = _make_env(tmp_path)
    proc_id = str(
        svc.write_memory("Never archive procedural.", layer="procedural", title="Core Rule", topic_hint="core")["id"]
    )
    ep_id = str(
        svc.write_memory("Important episodic item.", layer="episodic", title="Important Ep")["id"]
    )

    # Procedural cannot be archived manually.
    with pytest.raises(ValueError, match="Procedural rules are immune"):
        svc.set_lifecycle(proc_id, "archive")

    # Even if a rogue archive event is manually appended to lifecycle.jsonl, load_vault_state ignores it.
    with acquire_vault_lock(cfg.paths.locks_dir):
        append_lifecycle_event(cfg, LifecycleEvent(item_id=proc_id, action="archive", reason="rogue"))
    snap = load_vault_state(cfg)
    assert any("immune procedural" in w for w in snap.warnings)
    svc.rebuild(preserve_vectors=True)
    assert store.get_item(proc_id)["status"] == "consolidated"  # type: ignore[index]

    # Pinning an item blocks manual archival until unpinned.
    p_res = svc.set_lifecycle(ep_id, "pin", reason="user pinned")
    assert p_res["changed"] is True and p_res["pinned"] is True
    assert svc.set_lifecycle(ep_id, "pin")["changed"] is False

    with pytest.raises(ValueError, match="pinned and immune"):
        svc.set_lifecycle(ep_id, "archive")

    # Unpin allows archiving, and rebuild preserves it.
    assert svc.set_lifecycle(ep_id, "unpin")["pinned"] is False
    a_res = svc.set_lifecycle(ep_id, "archive", reason="manual cold")
    assert a_res["changed"] is True and a_res["status"] == "archived"
    svc.rebuild(preserve_vectors=True)
    assert store.get_item(ep_id)["status"] == "archived"  # type: ignore[index]


def test_post_v1_migration_null_confidence_falls_back_to_vault_sot(tmp_path: Path) -> None:
    """Right after v1->v2 SQLite migration (before rebuild), NULL items.confidence falls back to Vault facts."""
    home, cfg, store, _prim, _fb, svc = _make_env(tmp_path)
    now = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
    old_ts = _iso_days_ago(now, 100)

    low_id = _seed_semantic_fact(
        cfg, store, svc.router,
        fact_id="fct_nullconf_low",
        title="NullConf Low",
        claim="Low conf fact with NULL SQLite confidence.",
        confidence=0.70,
        created_at=old_ts,
    )
    high_id = _seed_semantic_fact(
        cfg, store, svc.router,
        fact_id="fct_nullconf_high",
        title="NullConf High",
        claim="High conf fact with NULL SQLite confidence.",
        confidence=0.92,
        created_at=old_ts,
    )
    # Simulate newly migrated DB where ALTER TABLE left confidence = NULL.
    conn = store.connect()
    try:
        conn.execute("UPDATE items SET confidence = NULL")
    finally:
        conn.close()

    dry = svc.archive_cold(dry_run=True, now=now)
    assert [c["item_id"] for c in dry.candidates] == [low_id]
    assert dry.candidates[0]["confidence"] == pytest.approx(0.70)
    assert dry.skipped_high_confidence == 1
    assert high_id not in [c["item_id"] for c in dry.candidates]


def test_mcp_6_tools_schema_and_include_archived_pinned_params(tmp_path: Path) -> None:
    home, cfg, store, _prim, _fb, svc = _make_env(tmp_path)
    summary = get_mcp_tools_schema_summary(cfg, service=svc)
    assert summary["ok"] is True
    assert summary["tool_count"] == 6
    by_name = {t["name"]: t for t in summary["tools"]}
    assert "pinned" in by_name["memory_write"]["parameters"]
    assert "include_archived" in by_name["memory_search"]["parameters"]

    # Call MCP tools directly via underlying functions.
    mcp = build_mcp_server(cfg, service=svc)
    tm = getattr(mcp, "_tool_manager")
    write_fn = tm._tools["memory_write"].fn
    search_fn = tm._tools["memory_search"].fn

    w_pin = write_fn("MCPPIN_TOKEN important pinned memory", title="MCP Pinned", pinned=True)
    assert w_pin["pinned"] is True
    w_cold = write_fn("MCPCOLD_TOKEN archivable memory", title="MCP Cold", pinned=False)
    svc.set_lifecycle(w_cold["id"], "archive")

    s_def = search_fn("MCPCOLD_TOKEN", mode="fts")
    assert all(h["item_id"] != w_cold["id"] for h in s_def["hits"])
    s_inc = search_fn("MCPCOLD_TOKEN", mode="fts", include_archived=True)
    assert any(h["item_id"] == w_cold["id"] for h in s_inc["hits"])


# ---------------------------------------------------------------------------
# 2. gc-vectors: orphan detection, coverage safety gate, --force, and doctor
# ---------------------------------------------------------------------------


def test_gc_vectors_safety_gate_force_unregistered_and_doctor(tmp_path: Path, capsys) -> None:
    home, cfg, store, prim, fb, svc = _make_env(tmp_path)
    res = svc.write_memory(
        "Vector GC regression test memory about sqlite-vec tables.",
        title="Vector GC Test",
        allow_embed_inline=True,
    )
    item = store.get_item(res["id"])
    assert item is not None
    chunk_rowid = int(item["chunks"][0]["rowid"])
    chunk_hash = str(item["chunks"][0]["chunk_hash"])

    # Create two orphan registered models (one primary, one offline_fallback) + one unregistered vec table
    # + one orphan pending_embed fingerprint.
    old_prim_fp = EmbeddingFingerprint(
        model_id="old-cloud-model-v0",
        provider="dashscope",
        dtype_or_quant="cloud_fp32",
        target_dim=64,
        supports_mrl=False,
    )
    old_fb_fp = EmbeddingFingerprint(
        model_id="old-local-model-v0",
        provider="CPUExecutionProvider",
        dtype_or_quant="onnx_int8",
        target_dim=32,
        supports_mrl=False,
    )
    unreg_table = "vec_p_deadbeef1234"
    orphan_pending_fp = "legacy|ghost-model|v0|fp32|v1|dim=16|mrl=0|norm=1|chunk=v1"

    conn = store.connect()
    try:
        conn.execute("BEGIN")
        old_prim_table = store.ensure_embed_model(conn, old_prim_fp, "primary")
        old_fb_table = store.ensure_embed_model(conn, old_fb_fp, "offline_fallback")
        conn.execute(
            f"INSERT INTO {old_prim_table}(chunk_rowid, embedding) VALUES (?, ?)",
            (chunk_rowid, pack_vector(_det_vec("old_p", 64))),
        )
        conn.execute(
            "INSERT INTO chunk_embeddings (chunk_rowid, fingerprint, chunk_hash, updated_at) VALUES (?, ?, ?, '2026-01-01T00:00:00Z')",
            (chunk_rowid, old_prim_fp.fingerprint_id, chunk_hash),
        )
        conn.execute(
            "INSERT INTO pending_embed (chunk_rowid, fingerprint, queued_at) VALUES (?, ?, '2026-01-01T00:00:00Z')",
            (chunk_rowid, old_fb_fp.fingerprint_id),
        )
        conn.execute(
            "INSERT INTO pending_embed (chunk_rowid, fingerprint, queued_at) VALUES (?, ?, '2026-01-01T00:00:00Z')",
            (chunk_rowid, orphan_pending_fp),
        )
        conn.execute(
            f"CREATE VIRTUAL TABLE {unreg_table} USING vec0(chunk_rowid INTEGER PRIMARY KEY, embedding float[16])"
        )
        conn.execute(
            f"INSERT INTO {unreg_table}(chunk_rowid, embedding) VALUES (?, ?)",
            (chunk_rowid, pack_vector(_det_vec("unreg", 16))),
        )
        conn.execute("COMMIT")
    finally:
        conn.close()

    # 1. Doctor detects orphan vector spaces as a warning (strict fails, non-strict exits 0).
    rc_doc = cli_main(["--root", str(home), "doctor"])
    doc_rep = json.loads(capsys.readouterr().out)
    assert rc_doc == 0
    assert doc_rep["status"] == "warn"
    assert doc_rep["checks"]["orphan_vector_spaces"]["ok"] is False
    assert doc_rep["checks"]["orphan_vector_spaces"]["orphan_total"] == 4
    assert any("gc-vectors" in w for w in doc_rep["warnings"])

    rc_doc_strict = cli_main(["--root", str(home), "doctor", "--strict"])
    _ = json.loads(capsys.readouterr().out)
    assert rc_doc_strict == 1

    # 2. Simulate active primary coverage < 100% by writing an unembedded item.
    svc.write_memory("Unembedded item lowering active coverage.", allow_embed_inline=False)

    # Dry-run strictly read-only: blocks primary & fallback orphans because both active coverages are 50% < 100%.
    rc_dry = cli_main(["--root", str(home), "gc-vectors", "--dry-run"])
    dry_rep = json.loads(capsys.readouterr().out)
    assert rc_dry == 0
    assert dry_rep["dry_run"] is True
    assert len(dry_rep["blocked_models"]) == 2
    assert len(dry_rep["blocked_unregistered_vec_tables"]) == 1
    assert dry_rep["would_drop_tables"] == []
    assert any("--force" in w for w in dry_rep["warnings"])

    # Real run WITHOUT --force must refuse dropping blocked same-role tables, only cleaning orphan pending fp.
    gc_blocked = svc.gc_vectors(dry_run=False, force=False)
    assert gc_blocked["dropped_tables"] == []
    assert gc_blocked["deleted_embed_models"] == 0
    assert gc_blocked["deleted_pending_embed"] == 1
    assert len(gc_blocked["blocked_models"]) == 2

    # 3. Drain active embeddings so both primary & offline_fallback reach 100% coverage.
    svc.drain_embeddings(respect_power=False)

    rc_gc = cli_main(["--root", str(home), "gc-vectors"])
    gc_rep = json.loads(capsys.readouterr().out)
    assert rc_gc == 0
    assert gc_rep["blocked_models"] == []
    assert set(gc_rep["dropped_tables"]) == {old_prim_table, old_fb_table, unreg_table}
    assert gc_rep["deleted_embed_models"] == 2
    assert gc_rep["deleted_chunk_embeddings"] == 1
    assert gc_rep["deleted_pending_embed"] == 1

    # Verify dropped virtual tables AND their sqlite-vec shadow tables are completely gone, while active tables remain.
    conn_chk = store.connect_readonly()
    try:
        all_tables = {
            str(r["name"])
            for r in conn_chk.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        for dropped in (old_prim_table, old_fb_table, unreg_table):
            assert not any(t == dropped or t.startswith(f"{dropped}_") for t in all_tables)
        assert prim.fingerprint.table_name("primary") in all_tables
        assert fb.fingerprint.table_name("offline_fallback") in all_tables
    finally:
        conn_chk.close()

    # Active hybrid search still works cleanly.
    sres = svc.search_memory("sqlite-vec tables", mode="hybrid")
    assert any(h.item_id == res["id"] for h in sres.hits)

    # Doctor returns healthy after GC!
    rc_after = cli_main(["--root", str(home), "doctor", "--strict"])
    rep_after = json.loads(capsys.readouterr().out)
    assert rc_after == 0
    assert rep_after["status"] == "healthy"
    assert rep_after["checks"]["orphan_vector_spaces"]["ok"] is True


def test_gc_vectors_force_overrides_incomplete_coverage_and_cli_commands(tmp_path: Path, capsys) -> None:
    home, cfg, store, _prim, _fb, svc = _make_env(tmp_path)
    svc.write_memory("Unembedded item so active coverage is 0%.", allow_embed_inline=False)

    old_fp = EmbeddingFingerprint(
        model_id="old-force-model",
        provider="dashscope",
        dtype_or_quant="cloud_fp32",
        target_dim=16,
        supports_mrl=False,
    )
    conn = store.connect()
    try:
        conn.execute("BEGIN")
        old_table = store.ensure_embed_model(conn, old_fp, "primary")
        conn.execute("COMMIT")
    finally:
        conn.close()

    # Without --force: blocked.
    res_no_force = svc.gc_vectors(dry_run=False, force=False)
    assert res_no_force["dropped_tables"] == []
    assert len(res_no_force["blocked_models"]) == 1

    # With --force via CLI: drops old table cleanly.
    rc = cli_main(["--root", str(home), "gc-vectors", "--force"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["dropped_tables"] == [old_table]
    assert out["deleted_embed_models"] == 1

    # Verify CLI write --pinned, pin/unpin/archive/unarchive, search --include-archived, archive-cold --dry-run.
    assert cli_main(["--root", str(home), "write", "CLIARCH_TOKEN body", "--title", "CLI Arch", "--no-embed", "--pinned"]) == 0
    w_out = json.loads(capsys.readouterr().out)
    assert w_out["pinned"] is True
    cid = w_out["id"]

    assert cli_main(["--root", str(home), "unpin", cid]) == 0
    assert json.loads(capsys.readouterr().out)["pinned"] is False

    assert cli_main(["--root", str(home), "archive", cid, "--reason", "cli test"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "archived"

    assert cli_main(["--root", str(home), "search", "CLIARCH_TOKEN", "--mode", "fts"]) == 0
    assert json.loads(capsys.readouterr().out)["hits"] == []

    assert cli_main(["--root", str(home), "search", "CLIARCH_TOKEN", "--mode", "fts", "--include-archived"]) == 0
    hits = json.loads(capsys.readouterr().out)["hits"]
    assert len(hits) == 1 and hits[0]["item_id"] == cid

    assert cli_main(["--root", str(home), "archive-cold", "--dry-run"]) == 0
    ac_out = json.loads(capsys.readouterr().out)
    assert ac_out["dry_run"] is True
    assert ac_out["skipped_already_archived"] >= 1

    assert cli_main(["--root", str(home), "unarchive", cid]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "raw"

    # Confirm DB stays at current schema version throughout.
    conn_ro = store.connect_readonly()
    try:
        assert get_db_schema_version(conn_ro) == CURRENT_DB_SCHEMA_VERSION
    finally:
        conn_ro.close()


# ---------------------------------------------------------------------------
# 3. Adversarial tests from independent GPT review
# ---------------------------------------------------------------------------


def test_adversarial_v1_dry_run_creates_zero_directories_or_files(tmp_path: Path, capsys) -> None:
    """Adversarial #1: v1 DB + NULL confidence + missing Vault subdirs must suffer zero filesystem mutation on dry-run."""
    home = tmp_path / "v1_ro_home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text("[vault_git]\nauto_commit = false\n", encoding="utf-8")
    cfg = load_config(home, load_dotenv_file=False)

    # Create only semantic/facts.jsonl and cache/memory.db (intentionally omit inbox/, episodic/, working/, procedural/, locks/).
    cfg.paths.semantic_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.cache_dir.mkdir(parents=True, exist_ok=True)
    (cfg.paths.semantic_dir / "facts.jsonl").write_text(
        json.dumps(
            {
                "id": "fct_v1_ro",
                "schema_version": 1,
                "topic_slug": "ro-topic",
                "title": "V1 RO Fact",
                "claim": "Old low confidence fact in v1 DB.",
                "l0_summary": "V1 RO Fact",
                "l1_outline": [],
                "tags": ["v1"],
                "source_ids": ["evt_x"],
                "confidence": 0.65,
                "status": "active",
                "supersedes_id": None,
                "conflict_with_ids": [],
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
                "content_hash": "h_v1_ro",
                "local_only": False,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    conn = sqlite3.connect(str(cfg.paths.db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE items (
                id TEXT PRIMARY KEY, layer TEXT NOT NULL, source_agent TEXT NOT NULL,
                source_ref TEXT NOT NULL, title TEXT NOT NULL DEFAULT '',
                l0_summary TEXT NOT NULL DEFAULT '', tags_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'raw', created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL, supersedes_id TEXT, content_hash TEXT NOT NULL,
                trust_level TEXT NOT NULL DEFAULT 'untrusted_memory',
                local_only INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE item_usage (
                item_id TEXT PRIMARY KEY, hit_count INTEGER NOT NULL DEFAULT 0, last_hit_at TEXT
            );
            INSERT INTO items VALUES (
                'fct_v1_ro', 'semantic', 'consolidator', 'semantic/facts.jsonl#L1',
                'V1 RO Fact', 'V1 RO Fact', '["v1"]', 'consolidated',
                '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', NULL, 'h_v1_ro', 'untrusted_memory', 0
            );
            PRAGMA user_version = 1;
            """
        )
        conn.commit()
    finally:
        conn.close()

    def _snapshot_tree(root: Path) -> set[tuple[str, bool]]:
        return {
            (p.relative_to(root).as_posix(), p.is_dir())
            for p in root.rglob("*")
        }

    tree_before = _snapshot_tree(home)
    db_bytes_before = cfg.paths.db_path.read_bytes()

    rc = cli_main(["--root", str(home), "archive-cold", "--dry-run"])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert rep["dry_run"] is True
    assert [c["item_id"] for c in rep["candidates"]] == ["fct_v1_ro"]
    assert rep["candidates"][0]["confidence"] == pytest.approx(0.65)
    assert _snapshot_tree(home) == tree_before
    assert cfg.paths.db_path.read_bytes() == db_bytes_before


def test_adversarial_vector_search_not_crowded_out_by_many_archived_neighbors(tmp_path: Path) -> None:
    """Adversarial #2: > k_fetch (95) closer archived vectors must NOT crowd out active vector hits."""
    home, cfg, store, prim, _fb, svc = _make_env(tmp_path)
    dim = prim.fingerprint.target_dim

    # Construct unit query vector along axis 0.
    qvec = [0.0] * dim
    qvec[0] = 1.0

    # Insert 95 archived items with vectors nearly identical to qvec (distance ~0),
    # followed by 2 active items slightly farther along axis 0/1.
    archived_ids: list[str] = []
    active_ids: list[str] = []
    entries: list[tuple[int, str, list[float]]] = []

    conn = store.connect()
    try:
        conn.execute("BEGIN")
        for idx in range(95):
            iid = f"evt_crowded_arch_{idx:03d}"
            archived_ids.append(iid)
            item = MemoryItem(
                id=iid,
                layer="episodic",
                source_agent="test",
                source_ref=f"episodic/2026-01.jsonl#L{idx+1}",
                title=f"Archived {idx}",
                l0_summary=f"Archived {idx}",
                tags=[],
                status="archived",
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:00Z",
                content_hash=f"ha_{idx}",
                archived_at="2026-06-01T00:00:00Z",
            )
            rids, _ = store.upsert_item_in_tx(conn, item, f"Archived noise {idx}")
            ch = conn.execute("SELECT chunk_hash FROM chunks WHERE rowid = ?", (rids[0],)).fetchone()["chunk_hash"]
            v = [0.0] * dim
            v[0] = 0.9999
            v[1] = 0.001 + idx * 1e-5
            norm = math.sqrt(sum(x * x for x in v))
            entries.append((rids[0], str(ch), [x / norm for x in v]))

        for idx in range(2):
            iid = f"evt_active_survivor_{idx}"
            active_ids.append(iid)
            item = MemoryItem(
                id=iid,
                layer="episodic",
                source_agent="test",
                source_ref=f"episodic/2026-12.jsonl#L{idx+1}",
                title=f"Active Survivor {idx}",
                l0_summary=f"Active Survivor {idx}",
                tags=[],
                status="consolidated",
                created_at="2026-12-01T00:00:00Z",
                updated_at="2026-12-01T00:00:00Z",
                content_hash=f"hs_{idx}",
            )
            rids, _ = store.upsert_item_in_tx(conn, item, f"Active survivor body {idx}")
            ch = conn.execute("SELECT chunk_hash FROM chunks WHERE rowid = ?", (rids[0],)).fetchone()["chunk_hash"]
            v = [0.0] * dim
            v[0] = 0.7
            v[1] = 0.7 + idx * 0.01
            norm = math.sqrt(sum(x * x for x in v))
            entries.append((rids[0], str(ch), [x / norm for x in v]))
        conn.execute("COMMIT")
    finally:
        conn.close()

    store.upsert_chunk_vectors_batch(entries, prim.fingerprint, "primary")

    # Default vector search (include_archived=False, limit=5) must progressively expand k past the 95 archived rows.
    hits = store.search_vector(qvec, prim.fingerprint, "primary", limit=5, include_archived=False)
    assert [h.item_id for h in hits] == active_ids


def test_adversarial_gc_vectors_verifies_vec0_rows_not_metadata_only(tmp_path: Path) -> None:
    """Adversarial #3: Missing vec0 rows despite intact chunk_embeddings must reduce coverage < 100% and block GC."""
    home, cfg, store, prim, _fb, svc = _make_env(tmp_path)
    res = svc.write_memory("Vec0 integrity test item.", allow_embed_inline=True)
    item = store.get_item(res["id"])
    assert item is not None
    rid = int(item["chunks"][0]["rowid"])

    old_fp = EmbeddingFingerprint(
        model_id="old-cloud-model-missing-vec",
        provider="dashscope",
        dtype_or_quant="cloud_fp32",
        target_dim=16,
        supports_mrl=False,
    )
    prim_table = prim.fingerprint.table_name("primary")
    conn = store.connect()
    try:
        conn.execute("BEGIN")
        old_table = store.ensure_embed_model(conn, old_fp, "primary")
        # Corrupt active vec0 table by removing the actual vector row while leaving chunk_embeddings intact.
        conn.execute(f"DELETE FROM {prim_table} WHERE chunk_rowid = ?", (rid,))
        conn.execute("COMMIT")
    finally:
        conn.close()

    dry = svc.gc_vectors(dry_run=True, force=False)
    assert dry["active_models"]["primary"]["coverage"] == 0.0
    assert dry["active_models"]["primary"]["metadata_chunks"] == 1
    assert dry["active_models"]["primary"]["missing_vec_rows"] == 1
    assert len(dry["blocked_models"]) == 1
    assert dry["would_drop_tables"] == []

    real = svc.gc_vectors(dry_run=False, force=False)
    assert real["dropped_tables"] == []
    assert real["deleted_embed_models"] == 0
    assert real["blocked_models"][0]["table_name"] == old_table


def test_adversarial_gc_vectors_preserves_anomalous_non_whitelisted_embed_model(tmp_path: Path) -> None:
    """Adversarial #4: Anomalous embed_models.table_name failing whitelist must keep metadata & table intact."""
    home, cfg, store, _prim, _fb, svc = _make_env(tmp_path)
    res = svc.write_memory("Baseline active item for whitelist test.", allow_embed_inline=True)
    item = store.get_item(res["id"])
    assert item is not None
    rid = int(item["chunks"][0]["rowid"])
    chash = str(item["chunks"][0]["chunk_hash"])

    anomalous_fp = "rogue|bad-model|v0|fp32|v1|dim=8|mrl=0|norm=1|chunk=v1"
    anomalous_table = "custom_non_vec_table"

    conn = store.connect()
    try:
        conn.execute("BEGIN")
        conn.execute(f"CREATE TABLE {anomalous_table} (id INTEGER PRIMARY KEY)")
        conn.execute(
            """
            INSERT INTO embed_models
                (fingerprint, role, table_name, model_id, target_dim, supports_mrl, normalized, created_at)
            VALUES (?, 'primary', ?, 'bad-model', 8, 0, 1, '2026-01-01T00:00:00Z')
            """,
            (anomalous_fp, anomalous_table),
        )
        conn.execute(
            "INSERT INTO chunk_embeddings (chunk_rowid, fingerprint, chunk_hash, updated_at) VALUES (?, ?, ?, '2026-01-01T00:00:00Z')",
            (rid, anomalous_fp, chash),
        )
        conn.execute(
            "INSERT INTO pending_embed (chunk_rowid, fingerprint, queued_at) VALUES (?, ?, '2026-01-01T00:00:00Z')",
            (rid, anomalous_fp),
        )
        conn.execute("COMMIT")
    finally:
        conn.close()

    # Even with --force, anomalous non-whitelisted table_name must NOT drop table or delete its metadata.
    gc_res = svc.gc_vectors(dry_run=False, force=True)
    assert gc_res["dropped_tables"] == []
    assert gc_res["deleted_embed_models"] == 0
    assert gc_res["deleted_chunk_embeddings"] == 0
    assert gc_res["deleted_pending_embed"] == 0
    assert len(gc_res["blocked_models"]) == 1
    assert any("whitelist" in w for w in gc_res["warnings"])

    conn_chk = store.connect_readonly()
    try:
        assert conn_chk.execute(
            "SELECT COUNT(*) FROM embed_models WHERE fingerprint = ?", (anomalous_fp,)
        ).fetchone()[0] == 1
        assert conn_chk.execute(
            "SELECT COUNT(*) FROM chunk_embeddings WHERE fingerprint = ?", (anomalous_fp,)
        ).fetchone()[0] == 1
        assert conn_chk.execute(
            "SELECT COUNT(*) FROM pending_embed WHERE fingerprint = ?", (anomalous_fp,)
        ).fetchone()[0] == 1
        assert conn_chk.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name = ?", (anomalous_table,)
        ).fetchone()[0] == 1
    finally:
        conn_chk.close()

