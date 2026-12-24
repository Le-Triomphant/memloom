"""Tests for Schema v3 optional `scope` filtering/boosting and `valid_from`/`valid_to` dual-timeline retrieval."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import pytest

from agent_memory.cli import main as cli_main
from agent_memory.config import AppConfig, load_config
from agent_memory.consolidator import (
    ConsolidationLLMOutput,
    ProposedFactPayload,
    run_consolidation,
)
from agent_memory.embedder.base import Embedder
from agent_memory.embedder.router import EmbedderRouter
from agent_memory.locking import acquire_vault_lock
from agent_memory.mcp_server import get_mcp_tools_schema_summary
from agent_memory.schema import (
    EmbeddingFingerprint,
    MemoryItem,
    SemanticFact,
    normalize_scope,
    normalize_validity_timestamp,
    trust_level_for_layer,
)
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


class _ConstantOrDetEmbedder(Embedder):
    def __init__(self, fp: EmbeddingFingerprint, *, constant: bool = False) -> None:
        self.fingerprint = fp
        self._constant = constant

    def is_available(self) -> bool:
        return True

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        if self._constant:
            v = [1.0 / math.sqrt(self.fingerprint.target_dim)] * self.fingerprint.target_dim
            return [v for _ in texts]
        return [_det_vec(t, self.fingerprint.target_dim) for t in texts]


def _make_env(
    tmp_path: Path, *, constant_vec: bool = False
) -> tuple[Path, AppConfig, MemoryStore, MemoryService]:
    home = tmp_path / "mem_home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text("[vault_git]\nauto_commit = false\n", encoding="utf-8")
    cfg = load_config(home, load_dotenv_file=False)
    store = MemoryStore(cfg)
    store.initialize()
    prim = _ConstantOrDetEmbedder(cfg.primary_embed.to_fingerprint(), constant=constant_vec)
    fb = _ConstantOrDetEmbedder(cfg.fallback_embed.to_fingerprint(), constant=constant_vec)
    router = EmbedderRouter(cfg, store, primary=prim, fallback=fb)
    svc = MemoryService(cfg, store=store, router=router)
    return home, cfg, store, svc


def _seed_semantic_fact(
    cfg: AppConfig,
    store: MemoryStore,
    svc: MemoryService,
    *,
    title: str,
    claim: str,
    scope: str = "global",
    valid_from: str | None = None,
    valid_to: str | None = None,
    topic_slug: str = "validity-topic",
) -> str:
    with acquire_vault_lock(cfg.paths.locks_dir):
        fact = SemanticFact(
            topic_slug=topic_slug,
            title=title,
            claim=claim,
            l0_summary=title,
            tags=["validity"],
            source_ids=["evt_seed_val"],
            scope=scope,
            valid_from=valid_from,
            valid_to=valid_to,
        )
        ref = append_semantic_fact(cfg, fact)
    item = MemoryItem(
        id=fact.id,
        layer="semantic",
        source_agent="consolidator",
        source_ref=ref,
        title=fact.title,
        l0_summary=fact.l0_summary,
        tags=fact.tags,
        status="consolidated",
        created_at=fact.created_at,
        updated_at=fact.updated_at,
        supersedes_id=None,
        content_hash=fact.content_hash,
        trust_level=trust_level_for_layer("semantic"),
        local_only=False,
        confidence=fact.confidence,
        scope=fact.scope,
        valid_from=fact.valid_from,
        valid_to=fact.valid_to,
    )
    rowids = store.upsert_item(item, fact.claim)
    svc.router.embed_item_chunks_best_effort(rowids, local_only=False)
    return fact.id


def test_scope_and_validity_validators() -> None:
    assert normalize_scope(None) == "global"
    assert normalize_scope("   ") == "global"
    assert normalize_scope(" Project/Agent-Memory ") == "project/agent-memory"
    assert normalize_scope("中文项目:测试") == "中文项目:测试"

    for bad in ("../escape", "/leading", "trailing/", "a//b", "has space", "bad\\slash"):
        with pytest.raises(ValueError):
            normalize_scope(bad)

    assert normalize_validity_timestamp(None) is None
    assert normalize_validity_timestamp("2026-06-15", end_of_day=False) == "2026-06-15T00:00:00.000000Z"
    assert normalize_validity_timestamp("2026-06-15", end_of_day=True) == "2026-06-15T23:59:59.999999Z"
    assert normalize_validity_timestamp("2026-06-15T08:00:00+08:00") == "2026-06-15T00:00:00.000000Z"

    with pytest.raises(ValueError, match="valid_from"):
        SemanticFact(
            topic_slug="bad-range",
            title="Inverted",
            claim="Inverted range",
            l0_summary="Inverted",
            source_ids=["evt_1"],
            valid_from="2026-12-01",
            valid_to="2026-01-01",
        )


def test_scope_filtering_boosting_and_strict_mode(tmp_path: Path) -> None:
    _home, _cfg, _store, svc = _make_env(tmp_path, constant_vec=True)

    # Identical text across 3 scopes so raw lexical/vector tie is broken strictly by scope boost.
    body = "Deployment convention SCOPEBOOST_TOKEN port 8443 configuration"
    r_global = svc.write_memory(body, title="Global Config", scope="global")
    r_proj_a = svc.write_memory(body, title="Project A Config", scope="project:alpha")
    r_proj_b = svc.write_memory(body, title="Project B Config", scope="project:beta")

    # 1. Default (scope=None): backward compatible, returns all 3 scopes.
    res_all = svc.search_memory("SCOPEBOOST_TOKEN", top_k=10, mode="hybrid")
    assert {h.item_id for h in res_all.hits} == {r_global["id"], r_proj_a["id"], r_proj_b["id"]}

    # 2. Scoped query (scope='project:alpha'): returns alpha + global (excludes beta), boosts alpha #1.
    res_a = svc.search_memory("SCOPEBOOST_TOKEN", top_k=10, mode="hybrid", scope="project:alpha")
    hit_ids_a = [h.item_id for h in res_a.hits]
    assert r_proj_b["id"] not in hit_ids_a
    assert set(hit_ids_a) == {r_proj_a["id"], r_global["id"]}
    assert hit_ids_a[0] == r_proj_a["id"]
    assert res_a.hits[0].score > res_a.hits[1].score

    # 3. Strict scope (strict_scope=True): excludes global fallback too.
    res_strict = svc.search_memory(
        "SCOPEBOOST_TOKEN",
        top_k=10,
        mode="hybrid",
        scope="project:alpha",
        strict_scope=True,
    )
    assert [h.item_id for h in res_strict.hits] == [r_proj_a["id"]]

    # 4. Vector search progressive k_fetch expansion: many other-scope vectors must not crowd out target scope.
    for i in range(12):
        svc.write_memory(f"Noise entry {i} for beta", title=f"Beta Noise {i}", scope="project:beta")
    res_vec = svc.search_memory(
        "SCOPEBOOST_TOKEN",
        top_k=2,
        mode="hybrid",
        scope="project:alpha",
        strict_scope=True,
    )
    assert [h.item_id for h in res_vec.hits] == [r_proj_a["id"]]


def test_validity_window_progressive_disclosure_and_as_of(tmp_path: Path) -> None:
    _home, cfg, store, svc = _make_env(tmp_path, constant_vec=True)

    # 1. No validity-bounded items yet: zero progressive-disclosure warning.
    id_always = _seed_semantic_fact(
        cfg,
        store,
        svc,
        title="Always Valid Rule",
        claim="Always valid ZQXALWAYS881 rule.",
    )
    res_clean = svc.search_memory("ZQXALWAYS881", mode="hybrid")
    assert [h.item_id for h in res_clean.hits] == [id_always]
    assert not any("expired" in w.lower() for w in res_clean.warnings)

    # 2. Seed an expired fact, a currently-valid fact, and a future fact sharing a query token.
    id_expired = _seed_semantic_fact(
        cfg,
        store,
        svc,
        title="Legacy 2024 Tariff",
        claim="ZQXTIMELINE771 old pricing tier from 2024.",
        valid_from="2024-01-01",
        valid_to="2024-12-31",
    )
    id_current = _seed_semantic_fact(
        cfg,
        store,
        svc,
        title="Current 2026 Tariff",
        claim="ZQXTIMELINE771 active pricing tier for 2026.",
        valid_from="2026-01-01",
        valid_to="2027-12-31",
    )
    id_future = _seed_semantic_fact(
        cfg,
        store,
        svc,
        title="Planned 2029 Tariff",
        claim="ZQXTIMELINE771 future pricing tier for 2029.",
        valid_from="2029-01-01",
        valid_to="2029-12-31",
    )

    # Default search at 2026-06-15 returns active facts (excludes expired & future), plus progressive-disclosure hint.
    res_2026 = svc.search_memory("ZQXTIMELINE771", mode="hybrid", as_of="2026-06-15T12:00:00Z")
    hit_ids_2026 = [h.item_id for h in res_2026.hits]
    assert hit_ids_2026[0] == id_current
    assert id_expired not in hit_ids_2026
    assert id_future not in hit_ids_2026
    assert res_2026.hits[0].valid_from == "2026-01-01T00:00:00.000000Z"
    assert res_2026.hits[0].valid_to == "2027-12-31T23:59:59.999999Z"
    assert any("Hidden 2 expired/not-yet-valid" in w for w in res_2026.warnings)

    # Zero-hit progressive disclosure: query matching ONLY an expired fact returns hits=[] + actionable warning.
    id_only_old = _seed_semantic_fact(
        cfg,
        store,
        svc,
        title="Retired Endpoint",
        claim="ZQXRETIRED991 old gateway v1.",
        valid_to="2024-06-01",
    )
    res_zero = svc.search_memory("ZQXRETIRED991", mode="fts", as_of="2026-06-15T12:00:00Z")
    assert res_zero.hits == []
    assert any("Hidden 1 expired/not-yet-valid" in w for w in res_zero.warnings)

    # Progressive retry with include_expired=True retrieves all 3 TIMELINE facts and ranks current ahead of expired/future.
    res_all = svc.search_memory(
        "ZQXTIMELINE771",
        mode="fts",
        include_expired=True,
        as_of="2026-06-15T12:00:00Z",
    )
    hit_ids = [h.item_id for h in res_all.hits]
    assert set(hit_ids) == {id_current, id_expired, id_future}
    assert hit_ids[0] == id_current
    assert not any("Hidden" in w for w in res_all.warnings)

    # Historical point-in-time query (as_of=2024-05-01) returns only the 2024 fact + retired endpoint is still valid.
    res_2024 = svc.search_memory("ZQXTIMELINE771", mode="fts", as_of="2024-05-01")
    assert [h.item_id for h in res_2024.hits] == [id_expired]
    res_old_ok = svc.search_memory("ZQXRETIRED991", mode="fts", as_of="2024-05-01")
    assert [h.item_id for h in res_old_ok.hits] == [id_only_old]


def test_consolidator_inherits_scope_and_guards_invalid_validity(tmp_path: Path) -> None:
    _home, cfg, store, svc = _make_env(tmp_path)
    w = svc.write_memory(
        "项目内部约定：API 网关在 2026 年底前使用 beta 路由。",
        title="Beta 路由窗口",
        scope="project:gateway",
        allow_embed_inline=False,
    )
    ev_id = str(w["id"])

    llm_out = ConsolidationLLMOutput(
        facts=[
            ProposedFactPayload(
                topic_slug="gateway-routing",
                title="Beta Route Window",
                claim="Use beta routing on gateway until end of 2026.",
                l0_summary="Gateway beta route window",
                tags=["gateway"],
                source_ids=[ev_id],
                confidence=0.92,
                scope=None,  # Should inherit 'project:gateway' from source event.
                valid_from="2026-01-01",
                valid_to="2026-12-31",
            ),
            ProposedFactPayload(
                topic_slug="gateway-routing",
                title="Malformed Date Defensive Fact",
                claim="Still accepted after dropping inverted validity window.",
                l0_summary="Defensive validity handling",
                tags=["gateway"],
                source_ids=[ev_id],
                confidence=0.90,
                scope="global",  # Single non-global source still inherits 'project:gateway'.
                valid_from="2027-01-01",
                valid_to="2025-01-01",  # Inverted -> safely stripped with warning.
            ),
        ],
        review_proposals=[],
        notes="test",
    )

    rep = run_consolidation(cfg, store, llm_output_override=llm_out)
    assert rep.status == "succeeded"
    assert rep.facts_written == 2
    assert any("inverted validity window" in w.lower() for w in rep.warnings)

    res = svc.search_memory(
        "beta routing",
        mode="fts",
        layers=["semantic"],
        scope="project:gateway",
        strict_scope=True,
        as_of="2026-06-01",
    )
    assert len(res.hits) == 1
    assert res.hits[0].scope == "project:gateway"
    assert res.hits[0].valid_from == "2026-01-01T00:00:00.000000Z"
    assert res.hits[0].valid_to == "2026-12-31T23:59:59.999999Z"

    res_def = svc.search_memory(
        "Defensive validity",
        mode="fts",
        layers=["semantic"],
        scope="project:gateway",
        strict_scope=True,
    )
    assert len(res_def.hits) == 1
    assert res_def.hits[0].valid_from is None
    assert res_def.hits[0].valid_to is None


def test_cli_and_mcp_schema_v3_contract(tmp_path: Path, capsys) -> None:
    home, cfg, _store, svc = _make_env(tmp_path)

    # MCP keeps exactly 6 tools with concise descriptions and new backward-compatible params.
    summary = get_mcp_tools_schema_summary(cfg, service=svc)
    assert summary["tool_count"] == 6
    by_name = {t["name"]: t for t in summary["tools"]}
    assert "scope" in by_name["memory_write"]["parameters"]
    assert "scope" not in by_name["memory_write"]["required"]
    for param in ("scope", "strict_scope", "include_expired", "as_of"):
        assert param in by_name["memory_search"]["parameters"]
        assert param not in by_name["memory_search"]["required"]

    # CLI write --scope & search --scope / --strict-scope / --include-expired / --as-of
    assert (
        cli_main(
            [
                "--root",
                str(home),
                "write",
                "CLI_SCOPE_TOKEN scoped body",
                "--title",
                "CLI Scope",
                "--scope",
                "project:cli-test",
                "--no-embed",
            ]
        )
        == 0
    )
    w_out = json.loads(capsys.readouterr().out)
    assert w_out["scope"] == "project:cli-test"

    assert (
        cli_main(
            [
                "--root",
                str(home),
                "search",
                "CLI_SCOPE_TOKEN",
                "--mode",
                "fts",
                "--scope",
                "project:cli-test",
                "--strict-scope",
            ]
        )
        == 0
    )
    s_out = json.loads(capsys.readouterr().out)
    assert len(s_out["hits"]) == 1
    assert s_out["hits"][0]["scope"] == "project:cli-test"

    assert (
        cli_main(
            [
                "--root",
                str(home),
                "search",
                "CLI_SCOPE_TOKEN",
                "--mode",
                "fts",
                "--scope",
                "project:other",
                "--strict-scope",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["hits"] == []

    # Invalid CLI --scope / --as-of / --top-k / --budget fail cleanly at argparse boundary (SystemExit(2)).
    for bad_argv in (
        ["--root", str(home), "search", "q", "--scope", "../escape"],
        ["--root", str(home), "search", "q", "--as-of", "not-a-date"],
        ["--root", str(home), "search", "q", "--top-k", "0"],
        ["--root", str(home), "search", "q", "--budget", "-10"],
        ["--root", str(home), "write", "body", "--scope", "../bad"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(bad_argv)
        assert exc_info.value.code == 2


def test_consolidator_blocks_cross_scope_spoofing(tmp_path: Path) -> None:
    """Adversarial test: LLM cannot assign a fact from project:alpha into project:beta or invent scopes."""
    _home, cfg, store, svc = _make_env(tmp_path)
    ev_a = str(
        svc.write_memory("Alpha secret port 9001", title="Alpha Port", scope="project:alpha", allow_embed_inline=False)["id"]
    )
    ev_b = str(
        svc.write_memory("Beta secret port 9002", title="Beta Port", scope="project:beta", allow_embed_inline=False)["id"]
    )
    ev_g = str(
        svc.write_memory("Global convention note", title="Global Note", scope="global", allow_embed_inline=False)["id"]
    )

    llm_out = ConsolidationLLMOutput(
        facts=[
            ProposedFactPayload(
                topic_slug="spoof-1",
                title="Spoofed Beta From Alpha",
                claim="ZQXALPHA101 claim",
                l0_summary="Spoofed",
                source_ids=[ev_a],
                confidence=0.95,
                scope="project:beta",  # Attempt to cross-write alpha event into beta!
            ),
            ProposedFactPayload(
                topic_slug="spoof-2",
                title="Cross Multi Scope Fact",
                claim="ZQXMULTI202 claim",
                l0_summary="Multi",
                source_ids=[ev_a, ev_b],
                confidence=0.95,
                scope="project:gamma",  # Multi non-global sources -> must become global.
            ),
            ProposedFactPayload(
                topic_slug="spoof-3",
                title="Invented Scope From Global",
                claim="ZQXGLOB303 claim",
                l0_summary="Global",
                source_ids=[ev_g],
                confidence=0.95,
                scope="project:delta",  # Global source -> must remain global.
            ),
        ],
        review_proposals=[],
        notes="adversarial",
    )

    rep = run_consolidation(cfg, store, llm_output_override=llm_out)
    assert rep.status == "succeeded"
    assert rep.facts_written == 3
    assert len([w for w in rep.warnings if "Overrode mismatched LLM scope" in w]) == 3

    # Alpha fact stayed strictly in project:alpha and is invisible to strict project:beta.
    assert svc.search_memory("ZQXALPHA101", mode="fts", layers=["semantic"], scope="project:beta", strict_scope=True).hits == []
    alpha_hits = svc.search_memory("ZQXALPHA101", mode="fts", layers=["semantic"], scope="project:alpha", strict_scope=True).hits
    assert len(alpha_hits) == 1 and alpha_hits[0].scope == "project:alpha"

    # Multi-scope and global-source facts both stayed global.
    multi_hits = svc.search_memory("ZQXMULTI202", mode="fts", layers=["semantic"]).hits
    assert len(multi_hits) == 1 and multi_hits[0].scope == "global"
    glob_hits = svc.search_memory("ZQXGLOB303", mode="fts", layers=["semantic"]).hits
    assert len(glob_hits) == 1 and glob_hits[0].scope == "global"


def test_progressive_disclosure_detects_vector_only_expired_match(tmp_path: Path) -> None:
    """When an expired fact matches ONLY via vector similarity (zero FTS overlap), default search still discloses it."""
    _home, cfg, store, svc = _make_env(tmp_path, constant_vec=True)
    expired_id = _seed_semantic_fact(
        cfg,
        store,
        svc,
        title="Old Subsidy",
        claim="Previous cloud voucher quota expired in 2024.",
        valid_to="2024-12-31",
    )

    # Query has zero lexical overlap with the claim, but constant_vec=True gives exact vector match.
    res_hidden = svc.search_memory("completely_unrelated_query_xyz", mode="hybrid", as_of="2026-06-01")
    assert res_hidden.hits == []
    assert any("Hidden 1 expired/not-yet-valid" in w for w in res_hidden.warnings)

    res_revealed = svc.search_memory(
        "completely_unrelated_query_xyz",
        mode="hybrid",
        include_expired=True,
        as_of="2026-06-01",
    )
    assert [h.item_id for h in res_revealed.hits] == [expired_id]
