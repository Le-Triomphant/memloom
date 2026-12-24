"""Network + power-aware dual-table embedder router."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from agent_memory.config import AppConfig
from agent_memory.embedder.base import Embedder, EmbedderError
from agent_memory.embedder.cloud_openai import CloudOpenAIEmbedder
from agent_memory.embedder.local_cpu import LocalCpuOnnxEmbedder
from agent_memory.power import get_power_state
from agent_memory.schema import EmbedRole, EmbeddingFingerprint, SearchModeUsed
from agent_memory.store import MemoryStore


@dataclass
class QueryEmbeddingResult:
    mode_used: SearchModeUsed
    role: EmbedRole | None
    fingerprint: EmbeddingFingerprint | None
    vector: list[float] | None
    warnings: list[str] = field(default_factory=list)


@dataclass
class DrainReport:
    primary_embedded: int = 0
    fallback_embedded: int = 0
    primary_failed: int = 0
    fallback_failed: int = 0
    fallback_deferred_battery: bool = False
    warnings: list[str] = field(default_factory=list)


class EmbedderRouter:
    """Routes online queries to primary, offline queries to CPU fallback, and drains pending_embed safely."""

    def __init__(
        self,
        cfg: AppConfig,
        store: MemoryStore,
        *,
        primary: Embedder | None = None,
        fallback: Embedder | None = None,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.primary: Embedder = primary or CloudOpenAIEmbedder(cfg.primary_embed)
        self.fallback: Embedder | None = (
            fallback
            if fallback is not None
            else (
                LocalCpuOnnxEmbedder(cfg.fallback_embed, cfg.paths.models_dir)
                if cfg.fallback_embed.enabled
                else None
            )
        )

    def embed_query(self, query: str, *, local_only: bool = False) -> QueryEmbeddingResult:
        """Route query vectorization: primary online -> CPU fallback offline -> FTS-only.

        When local_only=True, skip cloud primary completely and use only local CPU fallback / FTS5.
        """
        warnings: list[str] = []

        # 1. Try cloud primary first (when online and not forced local_only).
        if not local_only:
            if self.primary.is_available():
                try:
                    vecs = self.primary.embed_texts([query], is_query=True)
                    return QueryEmbeddingResult(
                        mode_used="hybrid_primary",
                        role="primary",
                        fingerprint=self.primary.fingerprint,
                        vector=vecs[0],
                        warnings=warnings,
                    )
                except Exception as exc:
                    warnings.append(f"Primary cloud embedder unavailable ({exc}); switching to offline fallback.")
            else:
                warnings.append("Primary cloud embedder not configured; using offline fallback.")

        # 2. Offline / cloud failure -> local CPU fallback table.
        if self.fallback is not None and self.fallback.is_available():
            try:
                vecs = self.fallback.embed_texts([query], is_query=True)
                return QueryEmbeddingResult(
                    mode_used="hybrid_offline_fallback",
                    role="offline_fallback",
                    fingerprint=self.fallback.fingerprint,
                    vector=vecs[0],
                    warnings=warnings,
                )
            except Exception as exc:
                warnings.append(f"Offline CPU fallback embedder failed ({exc}); falling back to FTS5.")
        else:
            warnings.append("Offline CPU fallback model not ready; falling back to FTS5.")

        # 3. FTS5-only degradation (never crashes).
        return QueryEmbeddingResult(
            mode_used="fts_fallback",
            role=None,
            fingerprint=None,
            vector=None,
            warnings=warnings,
        )

    def embed_item_chunks_best_effort(
        self,
        chunk_rowids: Sequence[int],
        *,
        allow_fallback_inline: bool = True,
        local_only: bool = False,
    ) -> str:
        """Best-effort inline embedding right after memory_write. Returns 'done' or 'queued'."""
        if not chunk_rowids:
            return "done"
        conn = self.store.connect()
        try:
            placeholders = ",".join("?" for _ in chunk_rowids)
            rows = conn.execute(
                f"SELECT rowid AS chunk_rowid, raw_text, chunk_hash FROM chunks WHERE rowid IN ({placeholders}) ORDER BY rowid",
                tuple(chunk_rowids),
            ).fetchall()
            chunks = [dict(r) for r in rows]
        finally:
            conn.close()
        if not chunks:
            return "done"

        primary_done = False
        fallback_done = False
        if not local_only and self.primary.is_available():
            allowed_rids = self.store.filter_cloud_eligible_chunks(
                [int(c["chunk_rowid"]) for c in chunks]
            )
            cloud_chunks = [c for c in chunks if int(c["chunk_rowid"]) in allowed_rids]
            if cloud_chunks:
                try:
                    vecs = self.primary.embed_texts(
                        [c["raw_text"] for c in cloud_chunks], is_query=False
                    )
                    self.store.upsert_chunk_vectors_batch(
                        [
                            (int(c["chunk_rowid"]), str(c["chunk_hash"]), v)
                            for c, v in zip(cloud_chunks, vecs)
                        ],
                        self.primary.fingerprint,
                        "primary",
                    )
                    primary_done = True
                except Exception as exc:
                    self.store.record_pending_error(
                        [int(c["chunk_rowid"]) for c in cloud_chunks],
                        self.primary.fingerprint.fingerprint_id,
                        str(exc),
                    )

        if (
            allow_fallback_inline
            and self.fallback is not None
            and self.fallback.is_available()
            and len(chunks) <= self.cfg.triggers.fallback_bulk_ac_only_threshold
        ):
            try:
                vecs = self.fallback.embed_texts([c["raw_text"] for c in chunks], is_query=False)
                self.store.upsert_chunk_vectors_batch(
                    [(int(c["chunk_rowid"]), str(c["chunk_hash"]), v) for c, v in zip(chunks, vecs)],
                    self.fallback.fingerprint,
                    "offline_fallback",
                )
                fallback_done = True
            except Exception as exc:
                self.store.record_pending_error(
                    [int(c["chunk_rowid"]) for c in chunks],
                    self.fallback.fingerprint.fingerprint_id,
                    str(exc),
                )

        if local_only:
            return "done" if fallback_done else "queued"
        return "done" if primary_done else "queued"

    def drain_pending_embeddings(
        self,
        *,
        limit_per_role: int = 128,
        respect_power: bool = True,
    ) -> DrainReport:
        """Backfill pending_embed queues independently for primary and offline_fallback tables."""
        report = DrainReport()

        # 1. Drain primary cloud queue (never send local_only privacy items to cloud!)
        prim_fp = self.primary.fingerprint
        prim_pending = self.store.fetch_pending_chunks(
            prim_fp.fingerprint_id,
            limit=limit_per_role,
            exclude_local_only=True,
        )
        if prim_pending and self.primary.is_available():
            allowed_rids = self.store.filter_cloud_eligible_chunks(
                [int(r["chunk_rowid"]) for r in prim_pending]
            )
            prim_pending = [r for r in prim_pending if int(r["chunk_rowid"]) in allowed_rids]
        if prim_pending and self.primary.is_available():
            try:
                vecs = self.primary.embed_texts([r["raw_text"] for r in prim_pending], is_query=False)
                written = self.store.upsert_chunk_vectors_batch(
                    [
                        (int(r["chunk_rowid"]), str(r["chunk_hash"]), v)
                        for r, v in zip(prim_pending, vecs)
                    ],
                    prim_fp,
                    "primary",
                )
                report.primary_embedded = written
            except (EmbedderError, Exception) as exc:
                report.primary_failed = len(prim_pending)
                report.warnings.append(f"Primary backfill failed: {exc}")
                self.store.record_pending_error(
                    [int(r["chunk_rowid"]) for r in prim_pending],
                    prim_fp.fingerprint_id,
                    str(exc),
                )

        # 2. Drain offline CPU fallback queue
        if self.fallback is not None and self.fallback.is_available():
            fb_fp = self.fallback.fingerprint
            fb_pending = self.store.fetch_pending_chunks(fb_fp.fingerprint_id, limit=limit_per_role)
            if fb_pending:
                if (
                    respect_power
                    and len(fb_pending) > self.cfg.triggers.fallback_bulk_ac_only_threshold
                ):
                    pstate = get_power_state()
                    if pstate.on_ac is False:
                        report.fallback_deferred_battery = True
                        report.warnings.append(
                            f"Deferred bulk CPU fallback embedding ({len(fb_pending)} chunks) on battery."
                        )
                        return report
                try:
                    vecs = self.fallback.embed_texts([r["raw_text"] for r in fb_pending], is_query=False)
                    written = self.store.upsert_chunk_vectors_batch(
                        [
                            (int(r["chunk_rowid"]), str(r["chunk_hash"]), v)
                            for r, v in zip(fb_pending, vecs)
                        ],
                        fb_fp,
                        "offline_fallback",
                    )
                    report.fallback_embedded = written
                except Exception as exc:
                    report.fallback_failed = len(fb_pending)
                    report.warnings.append(f"Offline CPU fallback backfill failed: {exc}")
                    self.store.record_pending_error(
                        [int(r["chunk_rowid"]) for r in fb_pending],
                        fb_fp.fingerprint_id,
                        str(exc),
                    )

        return report
