"""Stage 2 tests: MRL truncation, strict fingerprint isolation, online/offline degradation chain, and RRF."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import pytest

from agent_memory.config import load_config
from agent_memory.embedder.base import (
    DimensionMismatchError,
    Embedder,
    EmbedderError,
    normalize_and_truncate,
)
from agent_memory.embedder.router import EmbedderRouter
from agent_memory.schema import EmbedRole, EmbeddingFingerprint
from agent_memory.service import MemoryService
from agent_memory.store import MemoryStore, VectorDimensionMismatchError


class FakeEmbedder(Embedder):
    """Deterministic semantic fake embedder mapping concepts to orthogonal basis vectors."""

    CONCEPTS = [
        ("照片", "图片", "cv2", "汉字", "中文目录", "中文路径", "写图"),
        ("解压", "压缩包", "zip", "路径太长", "MAX_PATH"),
        ("406", "请求头", "OpenList", "对象存储"),
        ("沙箱", "EPERM", "权限", "sandbox", "Low"),
    ]

    def __init__(
        self,
        role: EmbedRole,
        fp: EmbeddingFingerprint,
        *,
        available: bool = True,
        fail: bool = False,
    ) -> None:
        self.role = role
        self.fingerprint = fp
        self._available = available
        self.fail = fail
        self.calls: list[tuple[list[str], bool]] = []

    def is_available(self) -> bool:
        return self._available

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.001] * self.fingerprint.target_dim
        lower = text.lower()
        for idx, keywords in enumerate(self.CONCEPTS):
            if any(kw.lower() in lower for kw in keywords):
                vec[idx * 4] += 10.0
                vec[idx * 4 + 1] += 3.0
        # Slight hash variation so distinct texts aren't identical
        vec[-1] = 0.05 + (sum(ord(c) for c in text) % 17) * 0.001
        return normalize_and_truncate(
            vec,
            self.fingerprint.target_dim,
            supports_mrl=self.fingerprint.supports_mrl,
        )

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        self.calls.append((list(texts), is_query))
        if self.fail:
            raise EmbedderError("Simulated network outage")
        return [self._encode_one(t) for t in texts]


def test_mrl_truncate_and_reject_mismatches() -> None:
    raw_high = [float(i + 1) for i in range(2560)]
    trunc_1024 = normalize_and_truncate(raw_high, 1024, supports_mrl=True)
    direct_1024 = normalize_and_truncate(raw_high[:1024], 1024, supports_mrl=True)
    assert len(trunc_1024) == 1024
    # L2 norm must be 1.0
    assert math.isclose(sum(x * x for x in trunc_1024), 1.0, rel_tol=1e-6)
    # Cosine similarity between truncated prefix and direct 1024d must be ~1.0
    cos = sum(a * b for a, b in zip(trunc_1024, direct_1024))
    assert math.isclose(cos, 1.0, rel_tol=1e-6)

    # Non-MRL larger vector rejected
    with pytest.raises(DimensionMismatchError):
        normalize_and_truncate(raw_high, 1024, supports_mrl=False)

    # Smaller vector always rejected
    with pytest.raises(DimensionMismatchError):
        normalize_and_truncate(raw_high[:512], 1024, supports_mrl=True)


def test_dual_table_isolation_degradation_and_backfill(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        """
[embedder.primary]
model_id = "demo-embedding-mrl"
target_dim = 2560
supports_mrl = true

[embedder.offline_fallback]
enabled = true
provider = "CPUExecutionProvider"
model_id = "BAAI/bge-small-zh-v1.5"
target_dim = 512
supports_mrl = false

[vault_git]
auto_commit = false
""",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path, load_dotenv_file=False)
    store = MemoryStore(cfg)
    store.initialize()

    primary = FakeEmbedder("primary", cfg.primary_embed.to_fingerprint())
    fallback = FakeEmbedder("offline_fallback", cfg.fallback_embed.to_fingerprint())
    router = EmbedderRouter(cfg, store, primary=primary, fallback=fallback)
    svc = MemoryService(cfg, store=store, router=router)

    # 1. Online writes populate both tables independently.
    r1 = svc.write_memory(
        "cv2.imwrite 写入含中文路径的图片时静默返回 False，必须用 imencode。",
        title="OpenCV写图坑",
        source_agent="agent-a",
    )
    r2 = svc.write_memory(
        "zipfile.extractall 遇到超 MAX_PATH 260 字符会报错。",
        title="Zip超长路径",
        source_agent="agent-b",
    )
    assert r1["embed_status"] == "done"
    assert r2["embed_status"] == "done"

    snap_online = svc.status()
    assert snap_online.vector_coverage_by_role["primary"] == 1.0
    assert snap_online.vector_coverage_by_role["offline_fallback"] == 1.0

    # 2. Online query uses primary ONLY and NEVER touches fallback!
    fb_calls_before = len(fallback.calls)
    res_online = svc.search_memory("照片存汉字目录失败")
    assert res_online.mode_used == "hybrid_primary"
    assert len(fallback.calls) == fb_calls_before
    assert res_online.hits[0].item_id == r1["id"]

    # 3. Simulate offline outage: writes succeed & queue primary pending_embed.
    primary.fail = True
    r3 = svc.write_memory(
        "OpenList 缺少 Accept 请求头会返回 HTTP 406 错误。",
        title="OpenList406",
        source_agent="agent-a",
    )
    assert r3["embed_status"] == "queued"
    assert svc.status().pending_embed_by_role["primary"] == 1

    # Synonym query offline hits via offline_fallback (different wording: 照片/汉字 -> cv2/中文路径).
    res_offline = svc.search_memory("照片存汉字目录失败")
    assert res_offline.mode_used == "hybrid_offline_fallback"
    assert res_offline.hits[0].item_id == r1["id"]

    # Offline doc-to-doc similarity search still reads local vec_primary without calling cloud!
    sim = svc.retriever.search_similar_by_item(r1["id"], top_k=3)
    assert sim.mode_used == "hybrid_primary"
    assert len(sim.hits) >= 1

    # 4. Disabling fallback smoothly degrades to FTS5 without crashing.
    fallback._available = False
    res_fts = svc.search_memory("HTTP 406")
    assert res_fts.mode_used == "fts_fallback"
    assert any(h.item_id == r3["id"] for h in res_fts.hits)

    # 5. Network recovery drains primary pending_embed back to 100% coverage.
    primary.fail = False
    fallback._available = True
    drain = svc.drain_embeddings(respect_power=False)
    assert drain.primary_embedded == 1
    snap_recovered = svc.status()
    assert snap_recovered.pending_embed_by_role["primary"] == 0
    assert snap_recovered.vector_coverage_by_role["primary"] == 1.0
    assert snap_recovered.vector_coverage_by_role["offline_fallback"] == 1.0

    # 6. Direct wrong-dimension write to vec0 is strictly rejected.
    with pytest.raises(VectorDimensionMismatchError):
        store.upsert_chunk_vector(
            1,
            "fakehash",
            cfg.primary_embed.to_fingerprint(),
            "primary",
            [0.1] * 512,  # Wrong dim for 2560d primary table!
        )


def test_item_level_rrf_prevents_long_note_crowding(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        """
[embedder.offline_fallback]
enabled = false
[retrieval]
chunk_max_chars = 120
chunk_overlap_chars = 10
max_chunks_per_item = 2
[vault_git]
auto_commit = false
""",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path, load_dotenv_file=False)
    svc = MemoryService(cfg)

    long_note = "\n\n".join(
        [f"第 {i} 段：关于数据库缓存与重建策略的详细说明，涵盖 SQLite WAL 并发锁。" for i in range(8)]
    )
    r_long = svc.write_memory(long_note, title="长篇WAL手册", allow_embed_inline=False)
    r_short = svc.write_memory(
        "短笔记：SQLite WAL 并发锁需要 busy_timeout 保护。",
        title="短篇WAL要点",
        allow_embed_inline=False,
    )

    res = svc.search_memory("SQLite WAL 并发锁", top_k=5, mode="fts")
    item_ids = [h.item_id for h in res.hits]
    # Deduplicated to item level: each item appears at most once!
    assert len(item_ids) == len(set(item_ids))
    assert r_long["id"] in item_ids
    assert r_short["id"] in item_ids
