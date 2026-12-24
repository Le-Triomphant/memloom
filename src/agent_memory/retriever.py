"""Hot + Cold dual-path retriever with item-level RRF fusion and token budget trimming."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from agent_memory.config import AppConfig
from agent_memory.embedder.router import EmbedderRouter
from agent_memory.schema import (
    DEFAULT_SCOPE,
    SearchHit,
    SearchModeUsed,
    SearchResponse,
    normalize_scope,
    normalize_validity_timestamp,
    utc_now_iso,
)
from agent_memory.store import FtsCandidate, MemoryStore, VectorCandidate
from agent_memory.tokenizer import estimate_tokens


def _truncate_for_budget(text: str, max_tokens: int) -> str:
    if estimate_tokens(text) <= max_tokens:
        return text
    # Approximate character cap conservatively for CJK/ASCII mixed text.
    char_cap = max(40, int(max_tokens * 1.4))
    return text[:char_cap].rstrip() + "..."


class MemoryRetriever:
    """Combines FTS5 (unicode61 + trigram) and single-role sqlite-vec via item-level RRF."""

    def __init__(
        self,
        cfg: AppConfig,
        store: MemoryStore,
        router: EmbedderRouter,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.router = router

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        layers: Sequence[str] | None = None,
        token_budget: int | None = None,
        mode: str = "hybrid",
        record_usage: bool = True,
        include_archived: bool = False,
        scope: str | None = None,
        strict_scope: bool = False,
        include_expired: bool = False,
        as_of: str | None = None,
    ) -> SearchResponse:
        k = top_k or self.cfg.retrieval.default_top_k
        budget = token_budget or self.cfg.retrieval.default_token_budget
        cand_limit = max(self.cfg.retrieval.candidate_limit, k * 4)
        rrf_k = self.cfg.retrieval.rrf_k
        max_per_item = self.cfg.retrieval.max_chunks_per_item
        target_scope = normalize_scope(scope) if scope is not None else None
        ref_ts = (
            normalize_validity_timestamp(as_of)
            if as_of is not None
            else utc_now_iso()
        )
        assert ref_ts is not None

        warnings: list[str] = []
        fts_hits: list[FtsCandidate] = self.store.search_fts(
            query,
            layers=layers,
            limit=cand_limit,
            include_archived=include_archived,
            scope=target_scope,
            strict_scope=strict_scope,
            include_expired=include_expired,
            as_of=ref_ts,
        )
        vec_hits: list[VectorCandidate] = []
        mode_used: SearchModeUsed = "fts_fallback"
        qvec: Sequence[float] | None = None
        qfp = None
        qrole = None

        if mode != "fts":
            qres = self.router.embed_query(query, local_only=(mode == "local"))
            mode_used = qres.mode_used
            warnings.extend(qres.warnings)
            if qres.vector is not None and qres.fingerprint is not None and qres.role is not None:
                qvec = qres.vector
                qfp = qres.fingerprint
                qrole = qres.role
                vec_hits = self.store.search_vector(
                    qres.vector,
                    qres.fingerprint,
                    qres.role,
                    layers=layers,
                    limit=cand_limit,
                    include_archived=include_archived,
                    scope=target_scope,
                    strict_scope=strict_scope,
                    include_expired=include_expired,
                    as_of=ref_ts,
                )
                if not vec_hits and fts_hits:
                    warnings.append(
                        f"Vector table ({qres.role}) returned 0 indexed chunks; results served via FTS5."
                    )

        # Progressive disclosure: when default search hides expired/not-yet-valid matches
        # (via either lexical or vector path), surface a lightweight hint to retry with include_expired=True.
        if not include_expired and self.store.has_inactive_validity_items(ref_ts):
            hidden_cnt = self.store.count_validity_excluded_matches(
                query,
                query_vec=qvec,
                fp=qfp,
                role=qrole,
                layers=layers,
                scope=target_scope,
                strict_scope=strict_scope,
                include_archived=include_archived,
                as_of=ref_ts,
                limit=cand_limit,
            )
            if hidden_cnt > 0:
                warnings.append(
                    f"Hidden {hidden_cnt} expired/not-yet-valid item(s); "
                    "retry with include_expired=True (or set as_of) if historical facts are needed."
                )

        # Collapse chunk hits to item-level rankings (cap per-item chunks so long notes cannot crowd out others).
        lex_rank_by_item: dict[str, int] = {}
        snippets_by_item: dict[str, list[str]] = defaultdict(list)
        lex_rank = 0
        for cand in fts_hits:
            if len(snippets_by_item[cand.item_id]) < max_per_item and cand.raw_text not in snippets_by_item[cand.item_id]:
                snippets_by_item[cand.item_id].append(cand.raw_text)
            if cand.item_id not in lex_rank_by_item:
                lex_rank += 1
                lex_rank_by_item[cand.item_id] = lex_rank

        vec_rank_by_item: dict[str, int] = {}
        vec_rank = 0
        for cand in vec_hits:
            if len(snippets_by_item[cand.item_id]) < max_per_item and cand.raw_text not in snippets_by_item[cand.item_id]:
                snippets_by_item[cand.item_id].append(cand.raw_text)
            if cand.item_id not in vec_rank_by_item:
                vec_rank += 1
                vec_rank_by_item[cand.item_id] = vec_rank

        all_item_ids = list(set(lex_rank_by_item.keys()) | set(vec_rank_by_item.keys()))
        if not all_item_ids:
            return SearchResponse(
                query=query,
                mode_used=mode_used,
                hits=[],
                total_candidates=0,
                token_budget=budget,
                token_used_est=0,
                warnings=warnings,
            )

        meta_map = self.store.get_items_by_ids(all_item_ids)
        scope_boost = self.cfg.retrieval.scope_boost
        expired_penalty = self.cfg.retrieval.expired_penalty
        scored: list[tuple[float, str, str, int | None, int | None]] = []
        for item_id in all_item_ids:
            meta = meta_map.get(item_id)
            if meta is None:
                continue
            lr = lex_rank_by_item.get(item_id)
            vr = vec_rank_by_item.get(item_id)
            score = (1.0 / (rrf_k + lr) if lr is not None else 0.0) + (
                1.0 / (rrf_k + vr) if vr is not None else 0.0
            )
            item_scope = str(meta.get("scope") or DEFAULT_SCOPE)
            if target_scope is not None and target_scope != DEFAULT_SCOPE and item_scope == target_scope:
                score *= scope_boost
            if include_expired:
                vf = meta.get("valid_from")
                vt = meta.get("valid_to")
                if (vf is not None and str(vf) > ref_ts) or (vt is not None and str(vt) < ref_ts):
                    score *= expired_penalty
            scored.append((score, str(meta["updated_at"]), item_id, lr, vr))

        # Deterministic sort: highest RRF score, newest updated_at, lowest item_id.
        scored.sort(key=lambda t: (-t[0], t[1], t[2]))
        # Reverse updated_at tie-break cleanly without negating strings:
        scored.sort(key=lambda t: t[2])
        scored.sort(key=lambda t: t[1], reverse=True)
        scored.sort(key=lambda t: t[0], reverse=True)

        hits: list[SearchHit] = []
        token_used = 0
        for score, _upd, item_id, lr, vr in scored[:k]:
            meta = meta_map[item_id]
            raw_snippet = "\n---\n".join(snippets_by_item[item_id])
            remaining = budget - token_used
            if hits and remaining < 60:
                break
            header_tokens = estimate_tokens(f"{meta['title']}\n{meta['l0_summary']}")
            snippet_cap = max(1, remaining - header_tokens)
            snippet = _truncate_for_budget(raw_snippet, snippet_cap) if remaining > header_tokens else ""
            hit_tokens = estimate_tokens(
                f"{meta['title']}\n{meta['l0_summary']}\n{snippet}" if snippet else f"{meta['title']}\n{meta['l0_summary']}"
            )
            if hits and token_used + hit_tokens > budget:
                break

            hits.append(
                SearchHit(
                    item_id=item_id,
                    layer=meta["layer"],
                    trust_level=meta["trust_level"],
                    title=meta["title"],
                    l0_summary=meta["l0_summary"],
                    snippet=snippet,
                    source_ref=meta["source_ref"],
                    tags=meta["tags"],
                    score=round(score, 6),
                    lexical_rank=lr,
                    vector_rank=vr,
                    created_at=meta["created_at"],
                    updated_at=meta["updated_at"],
                    supersedes_id=meta["supersedes_id"],
                    local_only=bool(meta.get("local_only", False)),
                    status=meta["status"],
                    pinned=bool(meta.get("pinned", False)),
                    scope=str(meta.get("scope") or DEFAULT_SCOPE),
                    valid_from=meta.get("valid_from"),
                    valid_to=meta.get("valid_to"),
                )
            )
            token_used += hit_tokens

        if record_usage and hits:
            try:
                self.store.record_hits([h.item_id for h in hits])
            except Exception as exc:
                warnings.append(f"Usage telemetry update skipped: {exc}")

        return SearchResponse(
            query=query,
            mode_used=mode_used,
            hits=hits,
            total_candidates=len(scored),
            token_budget=budget,
            token_used_est=token_used,
            warnings=warnings,
        )

    def search_similar_by_item(
        self,
        item_id: str,
        *,
        top_k: int = 8,
        layers: Sequence[str] | None = None,
        include_archived: bool = False,
        scope: str | None = None,
        strict_scope: bool = False,
        include_expired: bool = False,
        as_of: str | None = None,
    ) -> SearchResponse:
        """Offline-capable doc-to-doc similarity search using locally stored primary vectors."""
        prim_fp = self.router.primary.fingerprint
        vec = self.store.get_vector_by_item(item_id, prim_fp, "primary")
        if vec is None:
            return SearchResponse(
                query=f"similar:{item_id}",
                mode_used="fts_fallback",
                hits=[],
                total_candidates=0,
                token_budget=self.cfg.retrieval.default_token_budget,
                token_used_est=0,
                warnings=[f"No local primary vector found for item '{item_id}'."],
            )
        cands = self.store.search_vector(
            vec,
            prim_fp,
            "primary",
            layers=layers,
            limit=top_k * 3,
            include_archived=include_archived,
            scope=scope,
            strict_scope=strict_scope,
            include_expired=include_expired,
            as_of=as_of,
        )
        seen: dict[str, VectorCandidate] = {}
        for c in cands:
            if c.item_id == item_id or c.item_id in seen:
                continue
            seen[c.item_id] = c
            if len(seen) >= top_k:
                break
        meta_map = self.store.get_items_by_ids(list(seen.keys()))
        hits: list[SearchHit] = []
        for rank, (iid, cand) in enumerate(seen.items(), start=1):
            meta = meta_map.get(iid)
            if not meta:
                continue
            hits.append(
                SearchHit(
                    item_id=iid,
                    layer=meta["layer"],
                    trust_level=meta["trust_level"],
                    title=meta["title"],
                    l0_summary=meta["l0_summary"],
                    snippet=cand.raw_text[:400],
                    source_ref=meta["source_ref"],
                    tags=meta["tags"],
                    score=round(max(0.0, 1.0 - cand.distance), 6),
                    lexical_rank=None,
                    vector_rank=rank,
                    created_at=meta["created_at"],
                    updated_at=meta["updated_at"],
                    supersedes_id=meta["supersedes_id"],
                    local_only=bool(meta.get("local_only", False)),
                    status=meta["status"],
                    pinned=bool(meta.get("pinned", False)),
                    scope=str(meta.get("scope") or DEFAULT_SCOPE),
                    valid_from=meta.get("valid_from"),
                    valid_to=meta.get("valid_to"),
                )
            )
        return SearchResponse(
            query=f"similar:{item_id}",
            mode_used="hybrid_primary",
            hits=hits,
            total_candidates=len(hits),
            token_budget=self.cfg.retrieval.default_token_budget,
            token_used_est=sum(estimate_tokens(h.snippet) for h in hits),
            warnings=[],
        )
