"""Tests for derived SQLite item_usage telemetry and SemanticFact local_only rebuild isolation."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Sequence

from agent_memory.config import load_config
from agent_memory.embedder.base import Embedder
from agent_memory.embedder.router import EmbedderRouter
from agent_memory.locking import acquire_vault_lock
from agent_memory.schema import EmbeddingFingerprint, SemanticFact
from agent_memory.service import MemoryService
from agent_memory.store import MemoryStore
from agent_memory.vault_io import append_semantic_fact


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


class _SpyEmbedder(Embedder):
    def __init__(self, fp: EmbeddingFingerprint) -> None:
        self.fingerprint = fp
        self.calls: list[list[str]] = []

    def is_available(self) -> bool:
        return True

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        self.calls.append(list(texts))
        return [_det_vec(t, self.fingerprint.target_dim) for t in texts]


def test_usage_telemetry_tracks_hits_and_survives_rebuild(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "mem_home")
    store = MemoryStore(cfg)
    store.initialize()
    prim = _SpyEmbedder(cfg.primary_embed.to_fingerprint())
    fb = _SpyEmbedder(cfg.fallback_embed.to_fingerprint())
    router = EmbedderRouter(cfg, store, primary=prim, fallback=fb)
    svc = MemoryService(cfg, store=store, router=router)

    w1 = svc.write_memory("Alpha telemetry probe note about sqlite locks.", title="Alpha Probe", tags=["probe"])
    item_id = w1["id"]

    assert store.get_usage_stats([item_id]) == {}

    # Duplicate IDs inside a single record_hits call count as one hit.
    assert store.record_hits([item_id, item_id], accessed_at="2026-12-24T01:00:00Z") == 1
    stats = store.get_usage_stats([item_id])
    assert stats[item_id]["hit_count"] == 1
    assert stats[item_id]["last_hit_at"] == "2026-12-24T01:00:00Z"

    # Searching with record_usage=False must not increment hit_count.
    resp_ro = svc.search_memory("Alpha Probe", mode="fts", record_usage=False)
    assert any(h.item_id == item_id for h in resp_ro.hits)
    assert store.get_usage_stats([item_id])[item_id]["hit_count"] == 1

    # Searching with default record_usage=True increments hit_count and updates last_hit_at.
    resp = svc.search_memory("Alpha Probe", mode="fts")
    assert any(h.item_id == item_id for h in resp.hits)
    after = store.get_usage_stats([item_id])[item_id]
    assert after["hit_count"] == 2
    assert after["last_hit_at"] is not None
    assert after["last_hit_at"] != "2026-12-24T01:00:00Z"

    # Rebuilding derived projections from vault/ must preserve item_usage telemetry.
    store.rebuild(preserve_vectors=True)
    rebuilt_stats = store.get_usage_stats([item_id])[item_id]
    assert rebuilt_stats["hit_count"] == 2
    assert rebuilt_stats["last_hit_at"] == after["last_hit_at"]


def test_semantic_fact_local_only_not_queued_for_cloud_on_rebuild(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "mem_home")
    store = MemoryStore(cfg)
    store.initialize()
    prim = _SpyEmbedder(cfg.primary_embed.to_fingerprint())
    fb = _SpyEmbedder(cfg.fallback_embed.to_fingerprint())
    router = EmbedderRouter(cfg, store, primary=prim, fallback=fb)

    fact = SemanticFact(
        id="fct_local_test_001",
        topic_slug="user-preferences",
        title="Private identity fact",
        claim="Local-only semantic fact must never be queued for cloud primary embedding.",
        l0_summary="Private identity fact",
        tags=["privacy"],
        source_ids=["evt_local_src"],
        confidence=0.95,
        local_only=True,
    )
    with acquire_vault_lock(cfg.paths.locks_dir):
        append_semantic_fact(cfg, fact)

    store.rebuild(preserve_vectors=True)
    item = store.get_item(fact.id)
    assert item is not None
    assert item["local_only"] is True

    prim_pending = store.fetch_pending_chunks(prim.fingerprint.fingerprint_id, limit=50)
    fb_pending = store.fetch_pending_chunks(fb.fingerprint.fingerprint_id, limit=50)
    assert prim_pending == []
    assert len(fb_pending) == 1

    drain = router.drain_pending_embeddings(limit_per_role=50, respect_power=False)
    assert drain.primary_embedded == 0
    assert drain.fallback_embedded == 1
    assert prim.calls == []
