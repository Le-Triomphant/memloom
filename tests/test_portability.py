"""Tests for cross-OS portable sanitized export and idempotent import (`portability.py`)."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path
from typing import Sequence

import pytest

from agent_memory.cli import main as cli_main
from agent_memory.config import AppConfig, load_config
from agent_memory.embedder.base import Embedder
from agent_memory.embedder.router import EmbedderRouter
from agent_memory.locking import acquire_vault_lock
from agent_memory.migrations import SchemaVersionTooNewError
from agent_memory.portability import export_portable_bundle, import_portable_bundle
from agent_memory.schema import (
    ConsolidationRun,
    EmbeddingFingerprint,
    MemoryEvent,
    MemoryItem,
    ReviewQueueEntry,
    SemanticFact,
    SettlementRecord,
    trust_level_for_layer,
)
from agent_memory.service import MemoryService
from agent_memory.store import MemoryStore
from agent_memory.vault_io import (
    append_consolidation_run,
    append_episodic_archive,
    append_inbox_event,
    append_review_entry,
    append_semantic_fact,
    append_settlement,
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


def _make_env(tmp_path: Path, name: str) -> tuple[Path, AppConfig, MemoryStore, _FakeEmbedder, MemoryService]:
    home = tmp_path / name
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text("[vault_git]\nauto_commit = false\n", encoding="utf-8")
    cfg = load_config(home, load_dotenv_file=False)
    store = MemoryStore(cfg)
    store.initialize()
    prim = _FakeEmbedder(cfg.primary_embed.to_fingerprint())
    fb = _FakeEmbedder(cfg.fallback_embed.to_fingerprint())
    router = EmbedderRouter(cfg, store, primary=prim, fallback=fb)
    svc = MemoryService(cfg, store=store, router=router)
    return home, cfg, store, prim, svc


def _seed_rich_source(tmp_path: Path) -> tuple[Path, AppConfig, MemoryStore, MemoryService, dict[str, str]]:
    home, cfg, store, _prim, svc = _make_env(tmp_path, "src_home")
    ids: dict[str, str] = {}

    # Also plant a dummy .env file that must NEVER be exported.
    (home / ".env").write_text("MEMORY_API_KEY=super-secret-env-key-9999\n", encoding="utf-8")

    # 1. Public raw episodic event with host absolute paths in metadata (must be sanitized)
    with acquire_vault_lock(cfg.paths.locks_dir):
        pub_raw = MemoryEvent(
            layer="episodic",
            source_agent="antigravity",
            title="Public Raw Note",
            content="Public raw memory PUB_RAW_9101 for migration.",
            tags=["mig", "pub"],
            scope="project:alpha",
            pinned=True,
            metadata={
                "seed_source": r"D:\Workspace\DemoUser\Memory.md",
                "unix_path": "/Users/alice/private/notes.md",
            },
        )
        append_inbox_event(cfg, pub_raw)
        ids["pub_raw"] = pub_raw.id

        # 2. Public settled episodic event + settlement record
        pub_settled = MemoryEvent(
            layer="episodic",
            source_agent="codex",
            title="Settled Episodic",
            content="Settled episodic PUB_SETTLED_9102.",
            tags=["settled"],
            scope="project:alpha",
        )
        ep_ref = append_episodic_archive(cfg, pub_settled)
        append_settlement(
            cfg,
            SettlementRecord(run_id="run_pub_01", event_id=pub_settled.id, episodic_ref=ep_ref),
        )
        ids["pub_settled"] = pub_settled.id

        # 3. Private local_only episodic + settlement + lifecycle (must NEVER leak)
        priv_ev = MemoryEvent(
            layer="episodic",
            source_agent="antigravity",
            title="Private Diary",
            content="TOP_SECRET_PRIV_EVENT_9999 never export this.",
            tags=["private"],
            scope="project:personal",
            local_only=True,
        )
        priv_ep_ref = append_episodic_archive(cfg, priv_ev)
        append_settlement(
            cfg,
            SettlementRecord(run_id="run_priv_01", event_id=priv_ev.id, episodic_ref=priv_ep_ref),
        )
        ids["priv_ev"] = priv_ev.id

        # 4. Public & private working drafts
        pub_work = MemoryEvent(
            layer="working",
            source_agent="cli",
            title="Working Scratch",
            content="Public working draft PUB_WORK_9103.",
            scope="project:alpha",
        )
        append_inbox_event(cfg, pub_work)
        ids["pub_work"] = pub_work.id

        priv_work = MemoryEvent(
            layer="working",
            source_agent="cli",
            title="Private Scratch",
            content="TOP_SECRET_PRIV_WORK_9999.",
            local_only=True,
        )
        append_inbox_event(cfg, priv_work)
        ids["priv_work"] = priv_work.id

        # 5. Public semantic fact with validity window + scope + private semantic fact
        pub_fact = SemanticFact(
            topic_slug="alpha-rules",
            title="Alpha Timed Rule",
            claim="PUB_FACT_9104 valid throughout 2026.",
            l0_summary="Alpha timed rule",
            l1_outline=["Outline A"],
            tags=["alpha"],
            source_ids=[pub_settled.id],
            confidence=0.91,
            scope="project:alpha",
            valid_from="2026-01-01",
            valid_to="2026-12-31",
        )
        append_semantic_fact(cfg, pub_fact)
        ids["pub_fact"] = pub_fact.id

        priv_fact = SemanticFact(
            topic_slug="personal-facts",
            title="Private Identity",
            claim="TOP_SECRET_PRIV_FACT_9999.",
            l0_summary="Private identity",
            source_ids=[priv_ev.id],
            local_only=True,
        )
        append_semantic_fact(cfg, priv_fact)
        ids["priv_fact"] = priv_fact.id

        # 6. Public review + private review + public & private consolidation runs
        pub_rev = ReviewQueueEntry(
            action_type="merge_candidate",
            target_item_id=pub_fact.id,
            proposed={"title": "Merge pub", "claim": "Merged public claim"},
            evidence_ids=[pub_settled.id],
            reason="Public review",
        )
        append_review_entry(cfg, pub_rev)
        ids["pub_rev"] = pub_rev.id

        priv_rev = ReviewQueueEntry(
            action_type="update_procedural",
            target_item_id=priv_ev.id,
            proposed={"slug": "priv-rule", "title": "Priv", "content": "TOP_SECRET_PRIV_REV_9999", "local_only": True},
            evidence_ids=[priv_ev.id],
            reason="Private review",
        )
        append_review_entry(cfg, priv_rev)
        ids["priv_rev"] = priv_rev.id

        append_consolidation_run(
            cfg,
            ConsolidationRun(
                run_id="run_pub_01",
                trigger_reason="manual",
                model_id="test-model",
                input_event_ids=[pub_settled.id],
                items_in=1,
                items_out=1,
                status="succeeded",
            ),
        )
        append_consolidation_run(
            cfg,
            ConsolidationRun(
                run_id="run_priv_01",
                trigger_reason="manual",
                model_id="test-model",
                input_event_ids=[priv_ev.id],
                items_in=1,
                items_out=1,
                status="succeeded",
            ),
        )

    # 7. Public & private procedural rules
    r_proc_pub = svc.write_memory(
        "Always use UTF-8 without BOM for source code.",
        layer="procedural",
        title="Encoding Standard",
        topic_hint="encoding-standard",
        scope="project:alpha",
        pinned=True,
        allow_embed_inline=False,
    )
    ids["pub_proc"] = str(r_proc_pub["id"])

    r_proc_priv = svc.write_memory(
        "TOP_SECRET_PRIV_PROC_9999 private rule.",
        layer="procedural",
        title="Private Rule",
        topic_hint="private-rule",
        local_only=True,
        allow_embed_inline=False,
    )
    ids["priv_proc"] = str(r_proc_priv["id"])

    store.rebuild(preserve_vectors=False)

    # 8. Complex lifecycle transitions: archive then pin on public settled event; archive on private event.
    svc.set_lifecycle(ids["pub_settled"], "archive", reason="cold test", actor="test")
    svc.set_lifecycle(ids["pub_settled"], "pin", reason="pin archived item", actor="test")
    svc.set_lifecycle(ids["priv_ev"], "archive", reason="TOP_SECRET_PRIV_LIFECYCLE_9999", actor="test")

    return home, cfg, store, svc, ids


def test_sanitized_export_and_idempotent_import_roundtrip_zip(tmp_path: Path) -> None:
    _src_home, src_cfg, _src_store, _src_svc, ids = _seed_rich_source(tmp_path)
    bundle_zip = tmp_path / "portable_backup.zip"

    exp = export_portable_bundle(src_cfg, bundle_zip, exclude_local_only=True)
    assert exp.bundle_format == "zip"
    assert exp.exclude_local_only is True
    assert exp.excluded_local_only_items == 4  # priv_ev, priv_work, priv_fact, priv_proc
    assert exp.excluded_related_records >= 4  # priv settlement, lifecycle, review, run
    assert exp.events_exported == 2
    assert exp.working_exported == 1
    assert exp.facts_exported == 1
    assert exp.procedural_exported == 1
    assert exp.settlements_exported == 1
    assert exp.lifecycle_exported == 2  # archive + pin on pub_settled
    assert exp.reviews_exported == 1
    assert exp.runs_exported == 1

    # Inspect raw zip bytes: zero local_only secrets, zero .env, zero host absolute paths.
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        assert not any(".env" in n or ".git" in n or "cache" in n for n in names)
        all_text = "\n".join(zf.read(n).decode("utf-8") for n in names)
        for forbidden in (
            "TOP_SECRET_PRIV",
            "super-secret-env-key",
            ids["priv_ev"],
            ids["priv_work"],
            ids["priv_fact"],
            ids["priv_proc"],
            ids["priv_rev"],
            "D:\\Workspace",
            "/Users/alice",
        ):
            assert forbidden not in all_text, f"Leaked forbidden string in bundle: {forbidden}"
        # Basename preserved after host-path sanitization
        assert "Memory.md" in all_text
        assert "notes.md" in all_text

    # Dry-run import against a pristine target directory must create ZERO directories or files.
    dst_home = tmp_path / "dst_home"
    dst_home.mkdir()
    (dst_home / "config.toml").write_text("[vault_git]\nauto_commit = false\n", encoding="utf-8")
    dst_cfg = load_config(dst_home, load_dotenv_file=False)
    dst_store_ro = MemoryStore(dst_cfg, ensure_dirs=False)

    dry = import_portable_bundle(dst_cfg, dst_store_ro, bundle_zip, dry_run=True)
    assert dry.dry_run is True
    assert dry.events_imported == 2
    assert dry.working_imported == 1
    assert dry.facts_imported == 1
    assert dry.procedural_imported == 1
    assert dry.settlements_imported == 1
    assert dry.lifecycle_imported == 2
    assert not dst_cfg.paths.vault_dir.exists()
    assert not dst_cfg.paths.db_path.exists()

    # Real import into target home
    dst_store = MemoryStore(dst_cfg)
    dst_store.initialize()
    prim = _FakeEmbedder(dst_cfg.primary_embed.to_fingerprint())
    fb = _FakeEmbedder(dst_cfg.fallback_embed.to_fingerprint())
    dst_svc = MemoryService(dst_cfg, store=dst_store, router=EmbedderRouter(dst_cfg, dst_store, primary=prim, fallback=fb))

    imp1 = dst_svc.import_bundle(bundle_zip, dry_run=False)
    assert imp1.dry_run is False
    assert imp1.events_imported == 2
    assert imp1.facts_imported == 1
    assert imp1.procedural_imported == 1
    assert imp1.settlements_imported == 1
    assert imp1.lifecycle_imported == 2
    assert imp1.rebuild_items_indexed == 5  # 2 events + 1 working + 1 fact + 1 procedural
    assert imp1.rebuild_pending_queued > 0
    assert imp1.conflicts == []

    # Verify full v3 semantics preserved in target DB
    got_raw = dst_svc.get_memory(ids["pub_raw"])
    assert got_raw is not None
    assert got_raw["scope"] == "project:alpha"
    assert got_raw["pinned"] is True
    assert got_raw["status"] == "raw"

    got_settled = dst_svc.get_memory(ids["pub_settled"])
    assert got_settled is not None
    assert got_settled["status"] == "archived"
    assert got_settled["pinned"] is True
    assert got_settled["archived_at"] is not None

    got_fact = dst_svc.get_memory(ids["pub_fact"])
    assert got_fact is not None
    assert got_fact["scope"] == "project:alpha"
    assert got_fact["valid_from"] == "2026-01-01T00:00:00.000000Z"
    assert got_fact["valid_to"] == "2026-12-31T23:59:59.999999Z"

    got_proc = dst_svc.get_memory(ids["pub_proc"])
    assert got_proc is not None
    assert got_proc["scope"] == "project:alpha"
    assert got_proc["pinned"] is True
    assert got_proc["layer"] == "procedural"

    # Drain embeddings so vectors exist, then verify idempotent re-import produces 0 duplicate lines & 0 writes.
    dst_svc.drain_embeddings(respect_power=False)
    facts_lines_before = (dst_cfg.paths.semantic_dir / "facts.jsonl").read_text(encoding="utf-8").splitlines()
    lc_lines_before = (dst_cfg.paths.system_dir / "lifecycle.jsonl").read_text(encoding="utf-8").splitlines()

    imp2 = dst_svc.import_bundle(bundle_zip, dry_run=False)
    assert imp2.events_imported == 0
    assert imp2.working_imported == 0
    assert imp2.facts_imported == 0
    assert imp2.procedural_imported == 0
    assert imp2.procedural_routed_to_review == 0
    assert imp2.settlements_imported == 0
    assert imp2.lifecycle_imported == 0
    assert imp2.reviews_imported == 0
    assert imp2.runs_imported == 0
    assert imp2.skipped_existing >= 9
    assert imp2.conflicts == []
    assert (dst_cfg.paths.semantic_dir / "facts.jsonl").read_text(encoding="utf-8").splitlines() == facts_lines_before
    assert (dst_cfg.paths.system_dir / "lifecycle.jsonl").read_text(encoding="utf-8").splitlines() == lc_lines_before


def test_import_never_overwrites_existing_procedural_and_dedupes_reviews(tmp_path: Path) -> None:
    _src_home, src_cfg, _src_store, src_svc, _ids = _seed_rich_source(tmp_path)
    bundle_dir = tmp_path / "portable_dir"
    exp = export_portable_bundle(src_cfg, bundle_dir, exclude_local_only=True, bundle_format="dir")
    assert exp.bundle_format == "dir"

    # Target already has a DIFFERENT procedural rule with the same slug 'encoding-standard'.
    _dst_home, dst_cfg, _dst_store, _prim, dst_svc = _make_env(tmp_path, "dst_conflict")
    existing = dst_svc.write_memory(
        "Target-local rule: prefer UTF-8 with BOM for PowerShell scripts.",
        layer="procedural",
        title="Encoding Standard",
        topic_hint="encoding-standard",
        scope="global",
        allow_embed_inline=False,
    )
    existing_md_before = (dst_cfg.paths.procedural_dir / "encoding-standard.md").read_text(encoding="utf-8")

    imp1 = dst_svc.import_bundle(bundle_dir, dry_run=False)
    assert imp1.procedural_imported == 0
    assert imp1.procedural_routed_to_review == 1
    # Existing procedural file MUST NOT be overwritten!
    assert (dst_cfg.paths.procedural_dir / "encoding-standard.md").read_text(encoding="utf-8") == existing_md_before

    pending = dst_svc.review(status="pending")["entries"]
    proc_reviews = [e for e in pending if e["action_type"] == "update_procedural" and e["proposed"].get("slug") == "encoding-standard"]
    assert len(proc_reviews) == 1
    assert proc_reviews[0]["target_item_id"] == existing["id"]

    # Re-importing the exact same bundle must NOT stack duplicate pending review entries.
    imp2 = dst_svc.import_bundle(bundle_dir, dry_run=False)
    assert imp2.procedural_routed_to_review == 0
    pending2 = dst_svc.review(status="pending")["entries"]
    proc_reviews2 = [e for e in pending2 if e["action_type"] == "update_procedural" and e["proposed"].get("slug") == "encoding-standard"]
    assert len(proc_reviews2) == 1


def test_import_security_gates_checksum_zipslip_symlink_and_future_version(tmp_path: Path) -> None:
    _src_home, src_cfg, _src_store, _src_svc, _ids = _seed_rich_source(tmp_path)
    _dst_home, dst_cfg, dst_store, _prim, _dst_svc = _make_env(tmp_path, "dst_sec")

    # 1. Refuse exporting into vault/ or cache/
    with pytest.raises(ValueError, match="must not reside inside"):
        export_portable_bundle(src_cfg, src_cfg.paths.vault_dir / "nested.zip")
    with pytest.raises(ValueError, match="must not reside inside"):
        export_portable_bundle(src_cfg, src_cfg.paths.cache_dir / "nested.zip")

    # 2. Tampered file fails SHA-256 checksum gate
    tampered_dir = tmp_path / "tampered_dir"
    export_portable_bundle(src_cfg, tampered_dir, bundle_format="dir")
    facts_file = tampered_dir / "vault" / "semantic" / "facts.jsonl"
    facts_file.write_text(facts_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="Byte size mismatch|SHA-256"):
        import_portable_bundle(dst_cfg, dst_store, tampered_dir)

    # 3. Zip Slip traversal entry rejected
    slip_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(slip_zip, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"bundle_format_version": 1, "schema_version": 3, "files": []}))
        zf.writestr("../evil.txt", "pwned")
    with pytest.raises(ValueError, match="traversal|Invalid bundle"):
        import_portable_bundle(dst_cfg, dst_store, slip_zip)

    # 4. Undeclared .env inside zip rejected
    env_zip = tmp_path / "env_leak.zip"
    with zipfile.ZipFile(env_zip, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"bundle_format_version": 1, "schema_version": 3, "files": []}))
        zf.writestr(".env", "SECRET=1")
    with pytest.raises(ValueError, match="outside allowed"):
        import_portable_bundle(dst_cfg, dst_store, env_zip)

    # 5. Unix symlink inside zip rejected
    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"bundle_format_version": 1, "schema_version": 3, "files": []}))
        zi = zipfile.ZipInfo("vault/inbox/2026-01-01.jsonl")
        zi.external_attr = (0o120777 << 16)
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ValueError, match="Symlink"):
        import_portable_bundle(dst_cfg, dst_store, sym_zip)

    # 6. Future schema_version rejected cleanly
    future_zip = tmp_path / "future.zip"
    with zipfile.ZipFile(future_zip, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps({"bundle_format_version": 1, "schema_version": 999, "files": []}),
        )
    with pytest.raises(SchemaVersionTooNewError):
        import_portable_bundle(dst_cfg, dst_store, future_zip)


def test_include_local_only_migration_preserves_privacy_isolation_and_cli(
    tmp_path: Path, capsys
) -> None:
    src_home, _src_cfg, _src_store, _src_svc, ids = _seed_rich_source(tmp_path)
    full_zip = tmp_path / "full_private.zip"

    # CLI export --include-local-only
    rc_exp = cli_main(["--root", str(src_home), "export", str(full_zip), "--include-local-only"])
    assert rc_exp == 0
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["exclude_local_only"] is False
    assert exp_out["excluded_local_only_items"] == 0

    dst_home, dst_cfg, dst_store, prim, dst_svc = _make_env(tmp_path, "dst_priv_cli")

    # CLI import --dry-run
    rc_dry = cli_main(["--root", str(dst_home), "import", str(full_zip), "--dry-run"])
    assert rc_dry == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True
    assert dry_out["events_imported"] == 3

    # Real import + drain: local_only items MUST NOT leak into primary cloud embedder!
    imp = dst_svc.import_bundle(full_zip, dry_run=False)
    assert imp.events_imported == 3
    dst_svc.drain_embeddings(respect_power=False)

    all_primary_texts = "\n".join(t for batch in prim.calls for t in batch)
    assert "TOP_SECRET_PRIV" not in all_primary_texts

    doc = dst_svc.doctor()
    assert doc["checks"]["local_only_isolation"]["ok"] is True
    assert doc["checks"]["local_only_isolation"]["local_only_items"] == 4
    assert dst_svc.get_memory(ids["priv_fact"])["local_only"] is True  # type: ignore[index]


def test_embedded_path_redaction_and_content_path_option(tmp_path: Path) -> None:
    """Verify embedded Windows/Unix/workspace paths are scrubbed in metadata/reasons and optionally in content."""
    _home, cfg, store, _prim, svc = _make_env(tmp_path, "src_paths")
    with acquire_vault_lock(cfg.paths.locks_dir):
        ev = MemoryEvent(
            layer="episodic",
            source_agent="cli",
            title="Path test in /workspace/demo/app.py",
            content="See D:\\Users\\alice\\secret_proj\\notes.md and /workspace/demo/config.toml for details.",
            metadata={
                "nested": {
                    "note": "loaded from /Users/bob/docs/report.pdf and \\\\filesrv\\share\\spec.docx",
                    "ws": "mounted at /workspace/internal/run.sh",
                }
            },
        )
        append_inbox_event(cfg, ev)
    store.rebuild(preserve_vectors=False)
    svc.set_lifecycle(ev.id, "pin", reason="pinned from C:\\Temp\\audit.log", actor="test")

    # 1. Default export scrubs metadata & lifecycle reason (including embedded paths & /workspace) and reports content paths.
    zip_default = tmp_path / "default_export.zip"
    rep_def = export_portable_bundle(cfg, zip_default, exclude_local_only=True, redact_content_paths=False)
    assert rep_def.content_host_paths_detected == 1
    assert rep_def.manifest_sha256
    with zipfile.ZipFile(zip_default, "r") as zf:
        lc_text = zf.read("vault/system/lifecycle.jsonl").decode("utf-8")
        assert "C:\\Temp" not in lc_text
        assert "audit.log" in lc_text
        inbox_names = [n for n in zf.namelist() if n.startswith("vault/inbox/")]
        ev_rec = json.loads(zf.read(inbox_names[0]).decode("utf-8").splitlines()[0])
        meta_json = json.dumps(ev_rec["metadata"], ensure_ascii=False)
        for leaked in ("/Users/bob", "\\\\filesrv", "/workspace/internal"):
            assert leaked not in meta_json
        assert "report.pdf" in meta_json and "spec.docx" in meta_json and "run.sh" in meta_json

    # 2. With redact_content_paths=True, even embedded paths inside title/content are scrubbed cleanly.
    zip_redacted = tmp_path / "redacted_export.zip"
    rep_red = export_portable_bundle(cfg, zip_redacted, exclude_local_only=True, redact_content_paths=True)
    assert rep_red.redact_content_paths is True
    with zipfile.ZipFile(zip_redacted, "r") as zf:
        all_text = "\n".join(zf.read(n).decode("utf-8") for n in zf.namelist())
        for leaked in ("D:\\Users\\alice", "/workspace/demo", "/Users/bob", "\\\\filesrv", "C:\\Temp"):
            assert leaked not in all_text
        assert "notes.md" in all_text and "config.toml" in all_text


def test_import_zip_bomb_quota_and_crash_recovery_and_target_settlement_ref(tmp_path: Path) -> None:
    """Cover zip compression ratio bomb guard, post-Vault crash recovery rebuild, and target settlement line-ref resolution."""
    from agent_memory.portability import _read_bundle_files

    # 1. Compression ratio bomb guard (2 MiB of zeros compresses > 500x)
    bomb_zip = tmp_path / "bomb.zip"
    payload = b"0" * (2 * 1024 * 1024)
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "bundle_format_version": 1,
                    "schema_version": 3,
                    "files": [
                        {
                            "path": "vault/inbox/2026-01-01.jsonl",
                            "sha256": hashlib.sha256(payload).hexdigest(),
                            "bytes": len(payload),
                            "record_count": 1,
                        }
                    ],
                }
            ),
        )
        zf.writestr("vault/inbox/2026-01-01.jsonl", payload)
    with pytest.raises(ValueError, match="compression ratio|quota"):
        _read_bundle_files(bomb_zip)

    # 2. Single-file quota enforcement
    with pytest.raises(ValueError, match="quota"):
        _read_bundle_files(bomb_zip, max_member_bytes=1024)

    # 3. Crash recovery: Vault already has imported files, DB is empty/stale -> re-running import repairs projection!
    _src_home, src_cfg, _src_store, _src_svc, ids = _seed_rich_source(tmp_path / "crash")
    bundle = tmp_path / "crash_bundle.zip"
    export_portable_bundle(src_cfg, bundle, exclude_local_only=True)

    _dst_home, dst_cfg, dst_store, _prim, dst_svc = _make_env(tmp_path / "crash", "dst_crash")
    dst_svc.import_bundle(bundle, dry_run=False)
    # Simulate crash after Vault commit by wiping items table directly in SQLite while keeping Vault intact.
    conn = dst_store.connect()
    try:
        conn.execute("BEGIN")
        conn.execute("DELETE FROM items")
        conn.execute("COMMIT")
    finally:
        conn.close()
    assert dst_store.get_item(ids["pub_raw"]) is None

    repaired = dst_svc.import_bundle(bundle, dry_run=False)
    assert repaired.events_imported == 0
    assert repaired.projection_repaired is True
    assert repaired.rebuild_items_indexed == 5
    assert dst_store.get_item(ids["pub_raw"]) is not None

    # 4. Existing event in target at a DIFFERENT line number + new settlement from bundle uses TARGET episodic_ref.
    _s2_home, s2_cfg, _s2_store, _s2_prim, _s2_svc = _make_env(tmp_path / "setref", "src")
    _d2_home, d2_cfg, d2_store, _d2_prim, d2_svc = _make_env(tmp_path / "setref", "dst")
    shared_ev = MemoryEvent(
        id="evt_shared_line_test",
        layer="episodic",
        source_agent="cli",
        title="Shared Event",
        content="Shared event body for settlement ref test.",
        created_at="2026-05-10T10:00:00.000000Z",
    )
    # Target already has an earlier event on line 1, then shared_ev on line 2 (no settlement yet).
    with acquire_vault_lock(d2_cfg.paths.locks_dir):
        other_ev = MemoryEvent(
            id="evt_target_line1",
            layer="episodic",
            source_agent="cli",
            title="Target Line 1",
            content="Occupy line 1 in target episodic archive.",
            created_at="2026-05-01T10:00:00.000000Z",
        )
        append_episodic_archive(d2_cfg, other_ev)
        target_ref = append_episodic_archive(d2_cfg, shared_ev)
        assert target_ref == "episodic/2026-05.jsonl#L2"
    d2_store.rebuild(preserve_vectors=False)

    # Source has shared_ev on line 1 + a settlement pointing to #L1.
    with acquire_vault_lock(s2_cfg.paths.locks_dir):
        src_ref = append_episodic_archive(s2_cfg, shared_ev)
        assert src_ref == "episodic/2026-05.jsonl#L1"
        append_settlement(
            s2_cfg,
            SettlementRecord(run_id="run_setref", event_id=shared_ev.id, episodic_ref=src_ref),
        )
    setref_zip = tmp_path / "setref.zip"
    export_portable_bundle(s2_cfg, setref_zip, exclude_local_only=True)

    imp_set = d2_svc.import_bundle(setref_zip, dry_run=False)
    assert imp_set.settlements_imported == 1
    from agent_memory.vault_io import load_vault_state

    d2_snap = load_vault_state(d2_cfg, create_dirs=False)
    assert d2_snap.settlements[shared_ev.id].episodic_ref == "episodic/2026-05.jsonl#L2"


def test_import_intra_bundle_duplicate_procedural_id_and_unquoted_yaml_dates(tmp_path: Path) -> None:
    """Cover intra-bundle procedural ID collision guard and unquoted YAML date/datetime legacy frontmatter."""
    _dst_home, dst_cfg, dst_store, _prim, dst_svc = _make_env(tmp_path, "dst_yaml")

    md_a = (
        "---\n"
        "id: prc_dup_001\n"
        "schema_version: 1\n"
        "slug: rule-alpha\n"
        "title: Rule Alpha\n"
        "created_at: 2026-02-03\n"
        "updated_at: 2026-02-04T12:30:00Z\n"
        "local_only: false\n"
        "---\n\n# Rule Alpha\n\nFirst rule body.\n"
    ).encode("utf-8")
    md_b = (
        "---\n"
        "id: prc_dup_001\n"
        "schema_version: 1\n"
        "slug: rule-beta\n"
        "title: Rule Beta Conflicting Same ID\n"
        "created_at: 2026-02-03\n"
        "updated_at: 2026-02-04T12:30:00Z\n"
        "local_only: false\n"
        "---\n\n# Rule Beta Conflicting Same ID\n\nSecond conflicting body with same ID.\n"
    ).encode("utf-8")

    bundle_zip = tmp_path / "dup_proc_and_dates.zip"
    manifest = {
        "bundle_format_version": 1,
        "schema_version": 1,
        "exclude_local_only": True,
        "files": [
            {
                "path": "vault/procedural/rule-alpha.md",
                "sha256": hashlib.sha256(md_a).hexdigest(),
                "bytes": len(md_a),
                "record_count": 1,
            },
            {
                "path": "vault/procedural/rule-beta.md",
                "sha256": hashlib.sha256(md_b).hexdigest(),
                "bytes": len(md_b),
                "record_count": 1,
            },
        ],
    }
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("vault/procedural/rule-alpha.md", md_a)
        zf.writestr("vault/procedural/rule-beta.md", md_b)

    rep = dst_svc.import_bundle(bundle_zip, dry_run=False)
    assert rep.procedural_imported == 1
    assert len(rep.conflicts) == 1
    assert rep.conflicts[0]["kind"] == "ProceduralRule"
    assert (dst_cfg.paths.procedural_dir / "rule-alpha.md").is_file()
    assert not (dst_cfg.paths.procedural_dir / "rule-beta.md").exists()

    got = dst_store.get_item("prc_dup_001")
    assert got is not None
    assert got["title"] == "Rule Alpha"
    assert got["created_at"] == "2026-02-03T00:00:00.000000Z"
    assert got["updated_at"] == "2026-02-04T12:30:00.000000Z"
    assert got["scope"] == "global"
