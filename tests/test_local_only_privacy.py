"""Tests for the `local_only` privacy switch (local CPU fallback + FTS5 only, zero cloud leakage)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Sequence

from agent_memory.config import load_config
from agent_memory.consolidator import ConsolidationLLMOutput, run_consolidation
from agent_memory.embedder.base import Embedder
from agent_memory.embedder.router import EmbedderRouter
from agent_memory.schema import EmbeddingFingerprint
from agent_memory.service import MemoryService
from agent_memory.store import MemoryStore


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
    def __init__(self, fp: EmbeddingFingerprint, *, available: bool = True) -> None:
        self.fingerprint = fp
        self._available = available
        self.calls: list[list[str]] = []

    def is_available(self) -> bool:
        return self._available

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        self.calls.append(list(texts))
        return [_det_vec(t, self.fingerprint.target_dim) for t in texts]


def _make_service(tmp_path: Path):
    cfg = load_config(tmp_path / "mem_home")
    store = MemoryStore(cfg)
    store.initialize()
    prim = _SpyEmbedder(cfg.primary_embed.to_fingerprint())
    fb = _SpyEmbedder(cfg.fallback_embed.to_fingerprint())
    router = EmbedderRouter(cfg, store, primary=prim, fallback=fb)
    svc = MemoryService(cfg, store=store, router=router)
    return cfg, store, prim, fb, svc


def test_local_only_write_never_touches_primary_or_consolidation(tmp_path: Path) -> None:
    cfg, store, prim, fb, svc = _make_service(tmp_path)

    res = svc.write_memory(
        "发小叫林远，生日是 5 月 12 日，目前在杭州工作。",
        title="发小林远",
        tags=["人际关系", "隐私"],
        source_agent="test",
        local_only=True,
    )
    assert res["local_only"] is True
    assert res["indexed_fts"] is True
    assert res["embed_status"] == "done"
    assert prim.calls == [], "Primary cloud embedder must NOT be called for local_only items"
    assert len(fb.calls) == 1, "Local CPU fallback embedder should index local_only item"

    # Pending queue must contain zero rows for primary fingerprint
    prim_fp_id = cfg.primary_embed.to_fingerprint().fingerprint_id
    assert store.fetch_pending_chunks(prim_fp_id, exclude_local_only=False) == []

    # Status reports local_only_count separately and keeps inbox_pending_count at 0
    snap = svc.status()
    assert snap.local_only_count == 1
    assert snap.inbox_pending_count == 0
    assert snap.vector_coverage_by_role["primary"] == 1.0
    assert snap.vector_coverage_by_role["offline_fallback"] == 1.0

    # Consolidation skips local_only items completely (noop)
    crep = run_consolidation(
        cfg,
        store,
        trigger_reason="manual",
        llm_output_override=ConsolidationLLMOutput(facts=[]),
    )
    assert crep.status == "noop"
    assert crep.items_in == 0

    # mode='local' search finds it WITHOUT touching primary cloud embedder
    sres = svc.search_memory("林远 生日", mode="local")
    assert prim.calls == [], "mode='local' search must NOT send query to cloud primary"
    assert sres.mode_used == "hybrid_offline_fallback"
    assert any(h.item_id == res["id"] and h.local_only is True for h in sres.hits)


def test_drain_excludes_local_only_even_if_queued_in_primary(tmp_path: Path) -> None:
    cfg, store, prim, fb, svc = _make_service(tmp_path)
    res = svc.write_memory("私密备忘：家庭住址测试", local_only=True)
    item = store.get_item(res["id"])
    assert item is not None and item["local_only"] is True
    rid = item["chunks"][0]["rowid"]

    prim_fp_id = cfg.primary_embed.to_fingerprint().fingerprint_id
    # Forcibly inject a rogue pending_embed row for primary
    conn = store.connect()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO pending_embed (chunk_rowid, fingerprint, queued_at) VALUES (?, ?, '2026-01-01T00:00:00Z')",
            (rid, prim_fp_id),
        )
    finally:
        conn.close()

    report = svc.drain_embeddings(respect_power=False)
    assert report.primary_embedded == 0
    assert prim.calls == [], "drain_embeddings must never send local_only chunk to primary"


def test_rebuild_preserves_local_only_isolation(tmp_path: Path) -> None:
    cfg, store, prim, fb, svc = _make_service(tmp_path)
    priv = svc.write_memory("隐私条目：哥哥手机号尾号 0000", title="家人", local_only=True)
    pub = svc.write_memory("公开条目：本机使用 PowerShell 7", title="环境", local_only=False)

    prim_fp_id = cfg.primary_embed.to_fingerprint().fingerprint_id
    svc.rebuild(preserve_vectors=True)

    priv_item = store.get_item(priv["id"])
    pub_item = store.get_item(pub["id"])
    assert priv_item is not None and priv_item["local_only"] is True
    assert pub_item is not None and pub_item["local_only"] is False

    pending_prim = store.fetch_pending_chunks(prim_fp_id, exclude_local_only=False)
    pending_ids = {r["item_id"] for r in pending_prim}
    assert priv["id"] not in pending_ids, "Rebuild must not queue local_only item for primary"


def test_private_procedural_persists_across_rebuild(tmp_path: Path) -> None:
    cfg, store, prim, fb, svc = _make_service(tmp_path)
    res = svc.write_memory(
        "家庭紧急联系人称呼：老王",
        layer="procedural",
        title="紧急联系人",
        topic_hint="emergency-contact",
        source_agent="user",
        local_only=True,
    )
    assert res["local_only"] is True
    assert prim.calls == []

    prim_fp_id = cfg.primary_embed.to_fingerprint().fingerprint_id
    for preserve in (True, False):
        svc.rebuild(preserve_vectors=preserve)
        item = store.get_item(res["id"])
        assert item is not None and item["local_only"] is True
        pending_ids = {
            r["item_id"]
            for r in store.fetch_pending_chunks(prim_fp_id, exclude_local_only=False)
        }
        assert res["id"] not in pending_ids
        assert svc.drain_embeddings(respect_power=False).primary_embedded == 0
        assert prim.calls == []


def test_approve_private_procedural_review_stays_local_only(tmp_path: Path) -> None:
    cfg, store, prim, fb, svc = _make_service(tmp_path)
    # Seed existing procedural rule so the next write goes into review_queue
    svc.write_memory(
        "旧版本联系人规则",
        layer="procedural",
        title="私人联系人",
        topic_hint="private-contact",
        source_agent="user",
        local_only=True,
    )
    queued = svc.write_memory(
        "新版本联系人规则：仅限本地",
        layer="procedural",
        title="私人联系人",
        topic_hint="private-contact",
        source_agent="agent",
        local_only=True,
    )
    assert queued["review_queued"] is True

    decision = svc.review(action="approve", review_id=queued["review_id"], note="ok")
    assert decision["updated"]["status"] == "approved"

    prim_fp_id = cfg.primary_embed.to_fingerprint().fingerprint_id
    assert store.fetch_pending_chunks(prim_fp_id, exclude_local_only=False) == []
    assert svc.drain_embeddings(respect_power=False).primary_embedded == 0
    assert prim.calls == []


def test_consolidation_excludes_private_existing_facts_and_rules(tmp_path: Path, monkeypatch) -> None:
    from agent_memory import consolidator
    from agent_memory.schema import SemanticFact
    from agent_memory.vault_io import append_semantic_fact
    from agent_memory.locking import acquire_vault_lock

    cfg, store, prim, fb, svc = _make_service(tmp_path)
    svc.write_memory(
        "私密规则标题-绝密XYZ",
        layer="procedural",
        title="私密规则XYZ",
        topic_hint="secret-rule-xyz",
        local_only=True,
    )
    with acquire_vault_lock(cfg.paths.locks_dir):
        secret_fact = SemanticFact(
            topic_slug="secret-fact",
            title="私密事实ABC",
            claim="绝密事实内容ABC",
            l0_summary="绝密摘要ABC",
            source_ids=["evt_seed"],
            local_only=True,
        )
        append_semantic_fact(cfg, secret_fact)
    svc.write_memory("公开笔记：使用 PowerShell 7", title="公开环境", local_only=False)

    captured_prompts: list[str] = []

    def _fake_call(_cfg, sys_p: str, usr_p: str, client=None):
        captured_prompts.append(sys_p + "\n" + usr_p)
        return ConsolidationLLMOutput(facts=[])

    monkeypatch.setattr(consolidator, "_call_consolidator_llm", _fake_call)
    crep = run_consolidation(cfg, store, trigger_reason="manual")
    assert crep.status == "succeeded"
    assert len(captured_prompts) == 1
    assert "私密规则XYZ" not in captured_prompts[0]
    assert "私密事实ABC" not in captured_prompts[0]
    assert "绝密摘要ABC" not in captured_prompts[0]
    assert "公开环境" in captured_prompts[0]


def test_same_hash_flip_to_local_only_purges_primary_and_inline_guard(tmp_path: Path) -> None:
    cfg, store, prim, fb, svc = _make_service(tmp_path)
    res = svc.write_memory("敏感内容翻转测试", title="翻转测试", local_only=False)
    assert len(prim.calls) == 1
    item_dict = store.get_item(res["id"])
    assert item_dict is not None
    rid = item_dict["chunks"][0]["rowid"]

    from agent_memory.schema import MemoryItem
    prim_fp_id = cfg.primary_embed.to_fingerprint().fingerprint_id
    # Flip same-hash item to local_only=True
    flipped = MemoryItem(
        id=item_dict["id"],
        layer=item_dict["layer"],
        source_agent=item_dict["source_agent"],
        source_ref=item_dict["source_ref"],
        title=item_dict["title"],
        l0_summary=item_dict["l0_summary"],
        tags=item_dict["tags"],
        status=item_dict["status"],
        created_at=item_dict["created_at"],
        updated_at=item_dict["updated_at"],
        supersedes_id=item_dict["supersedes_id"],
        content_hash=item_dict["content_hash"],
        trust_level=item_dict["trust_level"],
        local_only=True,
    )
    store.upsert_item(flipped, "敏感内容翻转测试")

    conn = store.connect()
    try:
        emb_cnt = conn.execute(
            "SELECT COUNT(*) FROM chunk_embeddings WHERE chunk_rowid=? AND fingerprint=?",
            (rid, prim_fp_id),
        ).fetchone()[0]
        assert emb_cnt == 0, "Primary vector must be purged when item flips to local_only=True"
    finally:
        conn.close()

    # Even if a caller mistakenly passes local_only=False to inline embed, persisted DB state blocks it!
    prim.calls.clear()
    svc.router.embed_item_chunks_best_effort([rid], local_only=False)
    assert prim.calls == []


def test_local_search_with_fallback_unavailable_never_calls_primary(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "mem_home_nofb")
    store = MemoryStore(cfg)
    store.initialize()
    prim = _SpyEmbedder(cfg.primary_embed.to_fingerprint(), available=True)
    fb = _SpyEmbedder(cfg.fallback_embed.to_fingerprint(), available=False)
    router = EmbedderRouter(cfg, store, primary=prim, fallback=fb)
    svc = MemoryService(cfg, store=store, router=router)

    res = svc.write_memory("好友赵明在上海", title="好友赵明", local_only=True)
    sres = svc.search_memory("赵明 上海", mode="local")
    assert prim.calls == []
    assert sres.mode_used == "fts_fallback"
    assert any(h.item_id == res["id"] for h in sres.hits)

