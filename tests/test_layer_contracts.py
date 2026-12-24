"""Parameterized contract tests across all memory layers (working / episodic / semantic / procedural)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, get_args

import pytest

from agent_memory.config import AppConfig, load_config
from agent_memory.embedder.base import Embedder
from agent_memory.embedder.router import EmbedderRouter
from agent_memory.locking import acquire_vault_lock
from agent_memory.portability import export_portable_bundle, import_portable_bundle
from agent_memory.schema import (
    EmbeddingFingerprint,
    Layer,
    MemoryItem,
    SemanticFact,
    trust_level_for_layer,
)
from agent_memory.service import MemoryService
from agent_memory.store import MemoryStore
from agent_memory.vault_io import append_semantic_fact

ALL_LAYERS: tuple[Layer, ...] = ("working", "episodic", "semantic", "procedural")


@dataclass(frozen=True)
class LayerCapability:
    layer: Layer
    supports_supersedes: bool
    supersedes_exempt_why: str = ""


LAYER_CAPABILITIES: dict[Layer, LayerCapability] = {
    "working": LayerCapability(
        layer="working",
        supports_supersedes=False,
        supersedes_exempt_why="Working drafts use MemoryEvent which does not carry a supersedes_id field.",
    ),
    "episodic": LayerCapability(
        layer="episodic",
        supports_supersedes=False,
        supersedes_exempt_why="Append-only episodic MemoryEvent records do not carry supersedes_id; updates become semantic facts.",
    ),
    "semantic": LayerCapability(
        layer="semantic",
        supports_supersedes=True,
    ),
    "procedural": LayerCapability(
        layer="procedural",
        supports_supersedes=False,
        supersedes_exempt_why="Procedural rules evolve via slug + review_queue rather than supersedes_id chains.",
    ),
}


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
    def __init__(self, fp: EmbeddingFingerprint, *, available: bool = True) -> None:
        self.fingerprint = fp
        self._available = available
        self.calls: list[list[str]] = []

    def is_available(self) -> bool:
        return self._available

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        self.calls.append(list(texts))
        return [_det_vec(t, self.fingerprint.target_dim) for t in texts]


def _make_env(tmp_path: Path) -> tuple[AppConfig, MemoryStore, _FakeEmbedder, _FakeEmbedder, MemoryService]:
    home = tmp_path / "mem_home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text("[vault_git]\nauto_commit = false\n", encoding="utf-8")
    cfg = load_config(home, load_dotenv_file=False)
    store = MemoryStore(cfg)
    store.initialize()
    prim = _FakeEmbedder(cfg.primary_embed.to_fingerprint())
    fb = _FakeEmbedder(cfg.fallback_embed.to_fingerprint())
    router = EmbedderRouter(cfg, store, primary=prim, fallback=fb)
    svc = MemoryService(cfg, store=store, router=router)
    return cfg, store, prim, fb, svc


def _seed_layer_item(
    cfg: AppConfig,
    store: MemoryStore,
    svc: MemoryService,
    *,
    layer: Layer,
    content: str,
    title: str,
    local_only: bool,
    allow_embed_inline: bool = True,
    supersedes_id: str | None = None,
    topic_slug: str = "contract-topic",
) -> str:
    """Persist an item through the canonical SoT path of the given layer and return its ID."""
    if layer == "semantic":
        with acquire_vault_lock(cfg.paths.locks_dir):
            fact = SemanticFact(
                topic_slug=topic_slug,
                title=title,
                claim=content,
                l0_summary=title,
                tags=["contract", layer],
                source_ids=["evt_seed_contract"],
                supersedes_id=supersedes_id,
                local_only=local_only,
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
            supersedes_id=fact.supersedes_id,
            content_hash=fact.content_hash,
            trust_level=trust_level_for_layer("semantic"),
            local_only=fact.local_only,
        )
        rowids = store.upsert_item(item, fact.claim)
        if allow_embed_inline:
            svc.router.embed_item_chunks_best_effort(rowids, local_only=fact.local_only)
        return fact.id

    res = svc.write_memory(
        content,
        layer=layer,
        title=title,
        tags=["contract", layer],
        source_agent="contract-test",
        topic_hint=topic_slug,
        allow_embed_inline=allow_embed_inline,
        local_only=local_only,
    )
    assert res["review_queued"] is False
    return str(res["id"])


def _assert_zero_primary_leakage(store: MemoryStore, cfg: AppConfig, item_id: str) -> None:
    """Assert that a local_only item has zero presence in primary pending, metadata, or vec0 tables."""
    prim_fp = cfg.primary_embed.to_fingerprint()
    prim_fp_id = prim_fp.fingerprint_id
    prim_table = prim_fp.table_name("primary")

    conn = store.connect()
    try:
        rids = [
            int(r["rowid"])
            for r in conn.execute("SELECT rowid FROM chunks WHERE item_id = ?", (item_id,)).fetchall()
        ]
        assert rids, f"Item {item_id} must have at least one indexed chunk"
        ph = ",".join("?" for _ in rids)

        pending_cnt = int(
            conn.execute(
                f"SELECT COUNT(*) FROM pending_embed WHERE fingerprint = ? AND chunk_rowid IN ({ph})",
                (prim_fp_id, *rids),
            ).fetchone()[0]
        )
        assert pending_cnt == 0, f"local_only item {item_id} leaked into primary pending_embed"

        meta_cnt = int(
            conn.execute(
                f"SELECT COUNT(*) FROM chunk_embeddings WHERE fingerprint = ? AND chunk_rowid IN ({ph})",
                (prim_fp_id, *rids),
            ).fetchone()[0]
        )
        assert meta_cnt == 0, f"local_only item {item_id} leaked into primary chunk_embeddings"

        vec_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
            (prim_table,),
        ).fetchone()
        if vec_exists is not None:
            vec_cnt = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM {prim_table} WHERE chunk_rowid IN ({ph})",
                    tuple(rids),
                ).fetchone()[0]
            )
            assert vec_cnt == 0, f"local_only item {item_id} leaked into primary vec table {prim_table}"
    finally:
        conn.close()


def _assert_role_embedded(store: MemoryStore, fp: EmbeddingFingerprint, role: str, item_id: str) -> None:
    table = fp.table_name(role)  # type: ignore[arg-type]
    conn = store.connect()
    try:
        rids = [
            int(r["rowid"])
            for r in conn.execute("SELECT rowid FROM chunks WHERE item_id = ?", (item_id,)).fetchall()
        ]
        assert rids
        ph = ",".join("?" for _ in rids)
        meta_cnt = int(
            conn.execute(
                f"SELECT COUNT(*) FROM chunk_embeddings WHERE fingerprint = ? AND chunk_rowid IN ({ph})",
                (fp.fingerprint_id, *rids),
            ).fetchone()[0]
        )
        assert meta_cnt == len(rids), f"Item {item_id} missing chunk_embeddings for role={role}"

        vec_cnt = int(
            conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE chunk_rowid IN ({ph})",
                tuple(rids),
            ).fetchone()[0]
        )
        assert vec_cnt == len(rids), f"Item {item_id} missing vectors in {table}"
    finally:
        conn.close()


def test_layer_matrix_covers_all_schema_layers() -> None:
    """Guard against silent omissions if a new Layer literal is added to schema.py."""
    schema_layers = set(get_args(Layer))
    assert set(ALL_LAYERS) == schema_layers
    assert set(LAYER_CAPABILITIES.keys()) == schema_layers
    for layer, cap in LAYER_CAPABILITIES.items():
        if not cap.supports_supersedes:
            assert cap.supersedes_exempt_why.strip(), f"Layer {layer} exemption must state why"


@pytest.mark.parametrize("layer", ALL_LAYERS)
def test_layer_local_only_isolation_across_write_rebuild_and_drain(
    tmp_path: Path, layer: Layer
) -> None:
    cfg, store, prim, fb, svc = _make_env(tmp_path)
    marker = f"PRIVTOKEN_{layer}_9481"
    item_id = _seed_layer_item(
        cfg,
        store,
        svc,
        layer=layer,
        title=f"私密测试_{layer}",
        content=f"严格本地隐私记忆 {marker} 绝不外发云端。",
        local_only=True,
        allow_embed_inline=True,
        topic_slug=f"priv-{layer}",
    )

    assert prim.calls == [], f"Layer {layer} called cloud primary embedder on local_only write"
    assert len(fb.calls) == 1, f"Layer {layer} should embed inline via local CPU fallback"

    item = store.get_item(item_id)
    assert item is not None
    assert item["layer"] == layer
    assert item["local_only"] is True
    assert item["trust_level"] == trust_level_for_layer(layer)
    _assert_zero_primary_leakage(store, cfg, item_id)
    _assert_role_embedded(store, cfg.fallback_embed.to_fingerprint(), "offline_fallback", item_id)

    for preserve_vectors in (True, False):
        svc.rebuild(preserve_vectors=preserve_vectors)
        rebuilt = store.get_item(item_id)
        assert rebuilt is not None
        assert rebuilt["layer"] == layer
        assert rebuilt["local_only"] is True, f"Layer {layer} lost local_only across rebuild(preserve={preserve_vectors})"
        assert rebuilt["trust_level"] == trust_level_for_layer(layer)
        _assert_zero_primary_leakage(store, cfg, item_id)

        drain = svc.drain_embeddings(respect_power=False)
        assert drain.primary_embedded == 0
        assert prim.calls == [], f"Layer {layer} leaked to primary during drain after rebuild(preserve={preserve_vectors})"
        _assert_zero_primary_leakage(store, cfg, item_id)
        _assert_role_embedded(store, cfg.fallback_embed.to_fingerprint(), "offline_fallback", item_id)

        sres = svc.search_memory(marker, mode="local", layers=[layer])
        assert prim.calls == []
        matched = [h for h in sres.hits if h.item_id == item_id]
        assert matched, f"Layer {layer} local_only item not searchable via mode='local'"
        assert matched[0].layer == layer
        assert matched[0].local_only is True
        assert matched[0].trust_level == trust_level_for_layer(layer)


@pytest.mark.parametrize("layer", ALL_LAYERS)
def test_layer_public_lifecycle_across_write_rebuild_and_drain(
    tmp_path: Path, layer: Layer
) -> None:
    cfg, store, prim, fb, svc = _make_env(tmp_path)
    marker = f"PUBTOKEN_{layer}_7321"
    item_id = _seed_layer_item(
        cfg,
        store,
        svc,
        layer=layer,
        title=f"公开测试_{layer}",
        content=f"常规公开记忆 {marker} 支持双路检索。",
        local_only=False,
        allow_embed_inline=False,
        topic_slug=f"pub-{layer}",
    )

    assert prim.calls == []
    assert fb.calls == []

    drain1 = svc.drain_embeddings(respect_power=False)
    assert drain1.primary_embedded >= 1
    assert drain1.fallback_embedded >= 1
    _assert_role_embedded(store, cfg.primary_embed.to_fingerprint(), "primary", item_id)
    _assert_role_embedded(store, cfg.fallback_embed.to_fingerprint(), "offline_fallback", item_id)

    rep_keep = svc.rebuild(preserve_vectors=True)
    assert rep_keep.vectors_reused >= 2
    assert rep_keep.pending_queued == 0
    _assert_role_embedded(store, cfg.primary_embed.to_fingerprint(), "primary", item_id)
    _assert_role_embedded(store, cfg.fallback_embed.to_fingerprint(), "offline_fallback", item_id)

    rep_drop = svc.rebuild(preserve_vectors=False)
    assert rep_drop.pending_queued >= 2
    drain2 = svc.drain_embeddings(respect_power=False)
    assert drain2.primary_embedded >= 1
    assert drain2.fallback_embedded >= 1

    item = store.get_item(item_id)
    assert item is not None
    assert item["layer"] == layer
    assert item["local_only"] is False
    assert item["trust_level"] == trust_level_for_layer(layer)


@pytest.mark.parametrize("layer", ALL_LAYERS)
def test_layer_supersedes_contract(tmp_path: Path, layer: Layer) -> None:
    cfg, store, prim, _fb, svc = _make_env(tmp_path)
    cap = LAYER_CAPABILITIES[layer]

    if not cap.supports_supersedes:
        assert cap.supersedes_exempt_why.strip()
        item_id = _seed_layer_item(
            cfg,
            store,
            svc,
            layer=layer,
            title=f"无取代字段_{layer}",
            content=f"验证 {layer} 层 supersedes_id 恒为 None。",
            local_only=False,
            topic_slug=f"nosup-{layer}",
        )
        assert store.get_item(item_id)["supersedes_id"] is None  # type: ignore[index]
        svc.rebuild(preserve_vectors=True)
        assert store.get_item(item_id)["supersedes_id"] is None  # type: ignore[index]
        return

    # Semantic layer supports supersedes_id for both public and local_only facts.
    for is_private in (False, True):
        tag = "priv" if is_private else "pub"
        cfg_sub, store_sub, prim_sub, _fb_sub, svc_sub = _make_env(tmp_path / tag)
        old_id = _seed_layer_item(
            cfg_sub,
            store_sub,
            svc_sub,
            layer="semantic",
            title=f"旧规则_{tag}",
            content=f"旧版本语义结论 SUPOLD_{tag}",
            local_only=is_private,
            topic_slug=f"sup-{tag}",
        )
        new_id = _seed_layer_item(
            cfg_sub,
            store_sub,
            svc_sub,
            layer="semantic",
            title=f"新规则_{tag}",
            content=f"新版本语义结论 SUPNEW_{tag} 替代旧版。",
            local_only=is_private,
            supersedes_id=old_id,
            topic_slug=f"sup-{tag}",
        )

        for preserve_vectors in (True, False):
            svc_sub.rebuild(preserve_vectors=preserve_vectors)
            svc_sub.drain_embeddings(respect_power=False)
            got = svc_sub.get_memory(new_id)
            assert got is not None
            assert got["supersedes_id"] == old_id
            assert got["local_only"] is is_private
            if is_private:
                assert prim_sub.calls == []
                _assert_zero_primary_leakage(store_sub, cfg_sub, new_id)

            sres = svc_sub.search_memory(f"SUPNEW_{tag}", mode="local", layers=["semantic"])
            matched = [h for h in sres.hits if h.item_id == new_id]
            assert matched
            assert matched[0].supersedes_id == old_id
            assert matched[0].local_only is is_private


def test_direct_write_semantic_event_local_only_contract(tmp_path: Path) -> None:
    """Also cover direct write_memory(layer='semantic', local_only=True) inbox event path."""
    cfg, store, prim, _fb, svc = _make_env(tmp_path)
    res = svc.write_memory(
        "直接写入 semantic 层的私密事件 DIRECT_SEM_PRIV_42",
        layer="semantic",
        title="直写语义私密",
        local_only=True,
    )
    assert prim.calls == []
    _assert_zero_primary_leakage(store, cfg, res["id"])

    for preserve_vectors in (True, False):
        svc.rebuild(preserve_vectors=preserve_vectors)
        svc.drain_embeddings(respect_power=False)
        assert prim.calls == []
        got = store.get_item(res["id"])
        assert got is not None and got["local_only"] is True and got["layer"] == "semantic"
        _assert_zero_primary_leakage(store, cfg, res["id"])


def test_leakage_assertion_fails_when_primary_row_injected(tmp_path: Path) -> None:
    """Negative gate: verify _assert_zero_primary_leakage reliably turns red on any leak."""
    cfg, store, _prim, _fb, svc = _make_env(tmp_path)
    item_id = _seed_layer_item(
        cfg,
        store,
        svc,
        layer="semantic",
        title="负向注入检测",
        content="验证负向检测红灯。",
        local_only=True,
        topic_slug="neg-leak",
    )
    item = store.get_item(item_id)
    assert item is not None
    rid = int(item["chunks"][0]["rowid"])
    prim_fp_id = cfg.primary_embed.to_fingerprint().fingerprint_id

    conn = store.connect()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO pending_embed (chunk_rowid, fingerprint, queued_at) VALUES (?, ?, '2026-01-01T00:00:00Z')",
            (rid, prim_fp_id),
        )
    finally:
        conn.close()

    with pytest.raises(AssertionError, match="leaked into primary pending_embed"):
        _assert_zero_primary_leakage(store, cfg, item_id)


@pytest.mark.parametrize("layer", ALL_LAYERS)
def test_layer_pinned_contract_survives_rebuild(tmp_path: Path, layer: Layer) -> None:
    """Every layer must persist `pinned=True` in Vault SoT and preserve it across rebuild()."""
    cfg, store, _prim, _fb, svc = _make_env(tmp_path)
    if layer == "semantic":
        with acquire_vault_lock(cfg.paths.locks_dir):
            fact = SemanticFact(
                topic_slug="pinned-contract",
                title="Pinned Semantic",
                claim="Pinned semantic contract content.",
                l0_summary="Pinned Semantic",
                tags=["contract"],
                source_ids=["evt_pin_seed"],
                confidence=0.65,
                pinned=True,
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
            pinned=True,
            confidence=fact.confidence,
        )
        store.upsert_item(item, fact.claim)
        item_id = fact.id
    else:
        res = svc.write_memory(
            f"Pinned contract content for {layer}",
            layer=layer,
            title=f"Pinned {layer}",
            topic_hint=f"pin-{layer}",
            pinned=True,
        )
        assert res["pinned"] is True
        item_id = str(res["id"])

    assert store.get_item(item_id)["pinned"] is True  # type: ignore[index]
    for preserve_vectors in (True, False):
        svc.rebuild(preserve_vectors=preserve_vectors)
        rebuilt = store.get_item(item_id)
        assert rebuilt is not None
        assert rebuilt["pinned"] is True, f"Layer {layer} lost pinned across rebuild(preserve={preserve_vectors})"


@pytest.mark.parametrize("layer", ALL_LAYERS)
def test_layer_scope_contract_survives_rebuild(tmp_path: Path, layer: Layer) -> None:
    """Every layer must persist `scope` in Vault SoT and preserve it across rebuild()."""
    cfg, store, _prim, _fb, svc = _make_env(tmp_path)
    target_scope = f"project:alpha-{layer}"
    marker = f"SCOPETOK_{layer}_8812"

    if layer == "semantic":
        with acquire_vault_lock(cfg.paths.locks_dir):
            fact = SemanticFact(
                topic_slug=f"scope-{layer}",
                title=f"Scoped {layer}",
                claim=f"Scoped semantic claim {marker}",
                l0_summary=f"Scoped {layer}",
                tags=["contract"],
                source_ids=["evt_scope_seed"],
                scope=target_scope,
                valid_from="2026-01-01",
                valid_to="2099-12-31",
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
            scope=fact.scope,
            valid_from=fact.valid_from,
            valid_to=fact.valid_to,
        )
        store.upsert_item(item, fact.claim)
        item_id = fact.id
    else:
        res = svc.write_memory(
            f"Scoped content {marker} for {layer}",
            layer=layer,
            title=f"Scoped {layer}",
            topic_hint=f"scope-{layer}",
            scope=f"  Project:Alpha-{layer}  ",
        )
        assert res["scope"] == target_scope
        item_id = str(res["id"])

    got = store.get_item(item_id)
    assert got is not None
    assert got["scope"] == target_scope

    for preserve_vectors in (True, False):
        svc.rebuild(preserve_vectors=preserve_vectors)
        rebuilt = store.get_item(item_id)
        assert rebuilt is not None
        assert rebuilt["scope"] == target_scope, f"Layer {layer} lost scope across rebuild(preserve={preserve_vectors})"
        if layer == "semantic":
            assert rebuilt["valid_from"] == "2026-01-01T00:00:00.000000Z"
            assert rebuilt["valid_to"] == "2099-12-31T23:59:59.999999Z"

        # Scoped search finds exact scope and excludes unrelated scope.
        s_hit = svc.search_memory(marker, mode="fts", scope=target_scope, strict_scope=True)
        assert [h.item_id for h in s_hit.hits] == [item_id]
        assert s_hit.hits[0].scope == target_scope

        s_miss = svc.search_memory(marker, mode="fts", scope="project:unrelated")
        assert s_miss.hits == []


@pytest.mark.parametrize("layer", ALL_LAYERS)
def test_layer_portable_export_import_preserves_scope_and_blocks_local_only(
    tmp_path: Path, layer: Layer
) -> None:
    """Across all 4 layers, sanitized export strips local_only items and import preserves scope + local_only isolation."""
    cfg, store, _prim, _fb, svc = _make_env(tmp_path / "src")
    pub_scope = f"project:port-{layer}"
    pub_marker = f"PORTPUB_{layer}_5123"
    priv_marker = f"PORTPRIV_{layer}_9876"

    # Seed one public scoped item and one private local_only item in this layer.
    if layer == "semantic":
        with acquire_vault_lock(cfg.paths.locks_dir):
            pub_fact = SemanticFact(
                topic_slug=f"port-pub-{layer}",
                title=f"Port Pub {layer}",
                claim=f"Public portable {pub_marker}",
                l0_summary=f"Port Pub {layer}",
                source_ids=["evt_port_pub_seed"],
                scope=pub_scope,
                local_only=False,
            )
            priv_fact = SemanticFact(
                topic_slug=f"port-priv-{layer}",
                title=f"Port Priv {layer}",
                claim=f"Private portable {priv_marker}",
                l0_summary=f"Port Priv {layer}",
                source_ids=["evt_port_priv_seed"],
                scope=pub_scope,
                local_only=True,
            )
            ref_pub = append_semantic_fact(cfg, pub_fact)
            ref_priv = append_semantic_fact(cfg, priv_fact)
        for fact, ref in ((pub_fact, ref_pub), (priv_fact, ref_priv)):
            store.upsert_item(
                MemoryItem(
                    id=fact.id,
                    layer="semantic",
                    source_agent="consolidator",
                    source_ref=ref,
                    title=fact.title,
                    l0_summary=fact.l0_summary,
                    status="consolidated",
                    created_at=fact.created_at,
                    updated_at=fact.updated_at,
                    content_hash=fact.content_hash,
                    trust_level="untrusted_memory",
                    local_only=fact.local_only,
                    scope=fact.scope,
                ),
                fact.claim,
            )
        pub_id, priv_id = pub_fact.id, priv_fact.id
    else:
        pub_id = str(
            svc.write_memory(
                f"Public portable {pub_marker}",
                layer=layer,
                title=f"Port Pub {layer}",
                topic_hint=f"port-pub-{layer}",
                scope=pub_scope,
                local_only=False,
                allow_embed_inline=False,
            )["id"]
        )
        priv_id = str(
            svc.write_memory(
                f"Private portable {priv_marker}",
                layer=layer,
                title=f"Port Priv {layer}",
                topic_hint=f"port-priv-{layer}",
                scope=pub_scope,
                local_only=True,
                allow_embed_inline=False,
            )["id"]
        )

    # 1. Sanitized export (--exclude-local-only): must exclude private item, keep public item + scope.
    sanitized_zip = tmp_path / f"sanitized_{layer}.zip"
    exp = export_portable_bundle(cfg, sanitized_zip, exclude_local_only=True)
    assert exp.excluded_local_only_items == 1

    dst_cfg, dst_store, _dst_prim, _dst_fb, dst_svc = _make_env(tmp_path / "dst_sanitized")
    import_portable_bundle(dst_cfg, dst_store, sanitized_zip, dry_run=False)
    assert dst_store.get_item(priv_id) is None, f"Layer {layer} local_only item leaked through sanitized export!"
    got_pub = dst_store.get_item(pub_id)
    assert got_pub is not None
    assert got_pub["scope"] == pub_scope
    assert got_pub["local_only"] is False

    # 2. Full export (--include-local-only): private item survives import with strict primary isolation.
    full_zip = tmp_path / f"full_{layer}.zip"
    export_portable_bundle(cfg, full_zip, exclude_local_only=False)
    dst2_cfg, dst2_store, dst2_prim, _dst2_fb, dst2_svc = _make_env(tmp_path / "dst_full")
    import_portable_bundle(dst2_cfg, dst2_store, full_zip, dry_run=False)
    dst2_svc.drain_embeddings(respect_power=False)
    got_priv = dst2_store.get_item(priv_id)
    assert got_priv is not None
    assert got_priv["local_only"] is True
    assert got_priv["scope"] == pub_scope
    _assert_zero_primary_leakage(dst2_store, dst2_cfg, priv_id)
    assert not any(priv_marker in t for batch in dst2_prim.calls for t in batch)
