"""Tests for `agent-memory doctor` diagnostics and `requeue-dead-letters` recovery."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import pytest

from agent_memory.cli import main as cli_main
from agent_memory.config import AppConfig, load_config
from agent_memory.embedder.base import Embedder
from agent_memory.embedder.router import EmbedderRouter
from agent_memory.git_vault import ensure_vault_git_repo
from agent_memory.locking import acquire_vault_lock
from agent_memory.mcp_server import get_mcp_tools_schema_summary
from agent_memory.schema import EmbeddingFingerprint
from agent_memory.service import MemoryService
from agent_memory.store import DEFAULT_MAX_EMBED_ATTEMPTS, MemoryStore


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


def _make_home(tmp_path: Path, *, auto_commit: bool = False) -> Path:
    home = tmp_path / "mem_home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(
        f"[vault_git]\nauto_commit = {'true' if auto_commit else 'false'}\n",
        encoding="utf-8",
    )
    return home


def _make_env(tmp_path: Path, *, auto_commit: bool = False) -> tuple[Path, AppConfig, MemoryStore, _FakeEmbedder, _FakeEmbedder, MemoryService]:
    home = _make_home(tmp_path, auto_commit=auto_commit)
    cfg = load_config(home, load_dotenv_file=False)
    store = MemoryStore(cfg)
    store.initialize()
    prim = _FakeEmbedder(cfg.primary_embed.to_fingerprint())
    fb = _FakeEmbedder(cfg.fallback_embed.to_fingerprint())
    router = EmbedderRouter(cfg, store, primary=prim, fallback=fb)
    svc = MemoryService(cfg, store=store, router=router)
    return home, cfg, store, prim, fb, svc


def test_doctor_healthy_cli_json_and_mcp_schema(tmp_path: Path, capsys) -> None:
    home, cfg, _store, _prim, _fb, svc = _make_env(tmp_path, auto_commit=True)
    with acquire_vault_lock(cfg.paths.locks_dir):
        ensure_vault_git_repo(cfg)
    svc.write_memory("正常公开记忆", title="公开", local_only=False)
    svc.write_memory("正常隐私记忆", title="隐私", local_only=True)

    rc = cli_main(["--root", str(home), "doctor"])
    out = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert out["ok"] is True
    assert out["status"] == "healthy"
    assert out["errors"] == []
    assert out["warnings"] == []
    assert out["checks"]["sqlite_quick_check"]["ok"] is True
    assert out["checks"]["pending_embed"]["dead_letter_total"] == 0
    assert out["checks"]["local_only_isolation"]["ok"] is True
    assert out["checks"]["local_only_isolation"]["local_only_items"] == 1
    assert out["checks"]["locks"]["ok"] is True
    assert out["checks"]["vault_git"]["initialized"] is True
    assert out["checks"]["db_files"]["db_bytes"] > 0

    mcp_info = out["checks"]["mcp_schema"]
    assert mcp_info["ok"] is True
    assert mcp_info["tool_count"] == 6
    assert len(mcp_info["schema_sha256"]) == 64
    tool_names = [t["name"] for t in mcp_info["tools"]]
    assert "memory_write" in tool_names
    mw = next(t for t in mcp_info["tools"] if t["name"] == "memory_write")
    assert "local_only" in mw["parameters"]


def test_doctor_dead_letters_and_requeue_flow(tmp_path: Path, capsys) -> None:
    home, cfg, store, _prim, _fb, svc = _make_env(tmp_path)
    res1 = svc.write_memory("死信测试条目一", allow_embed_inline=False)
    res2 = svc.write_memory("活跃测试条目二", allow_embed_inline=False)
    item1 = store.get_item(res1["id"])
    item2 = store.get_item(res2["id"])
    assert item1 is not None and item2 is not None
    rid1 = int(item1["chunks"][0]["rowid"])
    rid2 = int(item2["chunks"][0]["rowid"])
    prim_fp = cfg.primary_embed.to_fingerprint().fingerprint_id
    fb_fp = cfg.fallback_embed.to_fingerprint().fingerprint_id

    conn = store.connect()
    try:
        conn.execute(
            "UPDATE pending_embed SET attempts = ?, last_error = 'timeout' WHERE chunk_rowid = ? AND fingerprint = ?",
            (DEFAULT_MAX_EMBED_ATTEMPTS, rid1, prim_fp),
        )
        conn.execute(
            "UPDATE pending_embed SET attempts = ?, last_error = 'onnx err' WHERE chunk_rowid = ? AND fingerprint = ?",
            (DEFAULT_MAX_EMBED_ATTEMPTS + 2, rid1, fb_fp),
        )
        conn.execute(
            "UPDATE pending_embed SET attempts = ?, last_error = 'transient' WHERE chunk_rowid = ? AND fingerprint = ?",
            (DEFAULT_MAX_EMBED_ATTEMPTS - 1, rid2, prim_fp),
        )
    finally:
        conn.close()

    # Doctor must detect both dead letters and return non-zero exit code.
    rc_bad = cli_main(["--root", str(home), "doctor"])
    rep_bad = json.loads(capsys.readouterr().out)
    assert rc_bad == 1
    assert rep_bad["ok"] is False
    assert rep_bad["status"] == "error"
    assert rep_bad["checks"]["pending_embed"]["dead_letter_total"] == 2
    assert rep_bad["checks"]["pending_embed"]["dead_letters_by_role"]["primary"] == 1
    assert rep_bad["checks"]["pending_embed"]["dead_letters_by_role"]["offline_fallback"] == 1
    assert rep_bad["checks"]["pending_embed"]["active_by_role"]["primary"] == 1

    # Dry run does not mutate DB.
    rc_dry = cli_main(["--root", str(home), "requeue-dead-letters", "--dry-run"])
    rep_dry = json.loads(capsys.readouterr().out)
    assert rc_dry == 0
    assert rep_dry["dry_run"] is True
    assert rep_dry["requeued_count"] == 2

    # Role-scoped requeue resets only primary first.
    rc_prim = cli_main(["--root", str(home), "requeue-dead-letters", "--role", "primary"])
    rep_prim = json.loads(capsys.readouterr().out)
    assert rc_prim == 0
    assert rep_prim["requeued_count"] == 1
    assert rep_prim["by_role"] == {"primary": 1}

    # Requeue remaining fallback dead letter.
    rc_all = cli_main(["--root", str(home), "requeue-dead-letters", "--role", "all"])
    rep_all = json.loads(capsys.readouterr().out)
    assert rc_all == 0
    assert rep_all["requeued_count"] == 1
    assert rep_all["by_role"]["offline_fallback"] == 1

    # Now doctor is healthy again and drain_embeddings can process rid1.
    rc_ok = cli_main(["--root", str(home), "doctor"])
    rep_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0
    assert rep_ok["ok"] is True

    drain = svc.drain_embeddings(respect_power=False)
    assert drain.primary_embedded == 2
    assert drain.fallback_embedded == 2


def test_doctor_detects_local_only_primary_leaks_and_requeue_refuses_them(
    tmp_path: Path, capsys
) -> None:
    home, cfg, store, _prim, _fb, svc = _make_env(tmp_path)
    res = svc.write_memory("私密泄漏检测", local_only=True)
    item = store.get_item(res["id"])
    assert item is not None
    rid = int(item["chunks"][0]["rowid"])
    prim_fp = cfg.primary_embed.to_fingerprint()
    prim_fp_id = prim_fp.fingerprint_id
    prim_table = prim_fp.table_name("primary")

    # 1. Inject dead-lettered rogue primary pending_embed row for local_only item.
    conn = store.connect()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO pending_embed (chunk_rowid, fingerprint, queued_at, attempts, last_error) "
            "VALUES (?, ?, '2026-01-01T00:00:00Z', 12, 'rogue')",
            (rid, prim_fp_id),
        )
    finally:
        conn.close()

    rc = cli_main(["--root", str(home), "doctor"])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert rep["ok"] is False
    assert rep["checks"]["local_only_isolation"]["leaked_pending_embed"] == 1

    # requeue-dead-letters must NEVER re-activate a local_only row in primary queue.
    rq = svc.requeue_dead_letters(role="primary")
    assert rq["requeued_count"] == 0
    assert rq["skipped_local_only_primary"] == 1

    # 2. Also inject leaked chunk_embeddings and vec_p_* row to verify full triple-check.
    vec_blob = _det_vec("leak", prim_fp.target_dim)
    from agent_memory.store import pack_vector

    conn = store.connect()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO chunk_embeddings (chunk_rowid, fingerprint, chunk_hash, updated_at) "
            "VALUES (?, ?, 'h', '2026-01-01T00:00:00Z')",
            (rid, prim_fp_id),
        )
        conn.execute(
            f"INSERT OR REPLACE INTO {prim_table} (chunk_rowid, embedding) VALUES (?, ?)",
            (rid, pack_vector(vec_blob)),
        )
    finally:
        conn.close()

    doc = svc.doctor()
    assert doc["ok"] is False
    iso = doc["checks"]["local_only_isolation"]
    assert iso["leaked_pending_embed"] == 1
    assert iso["leaked_chunk_embeddings"] == 1
    assert iso["leaked_vec_rows"] == 1
    assert iso["leak_total"] == 3


def test_doctor_detects_stale_lock_meta_and_dangling_tmp_strict_mode(
    tmp_path: Path, capsys
) -> None:
    home, cfg, _store, _prim, _fb, svc = _make_env(tmp_path)
    # Normal lock acquire+release leaves an empty .lock file which must NOT be flagged.
    with acquire_vault_lock(cfg.paths.locks_dir):
        pass
    assert svc.doctor()["ok"] is True

    # Dangling temp file produces warning (rc=0 normally, rc=1 with --strict).
    tmp_file = cfg.paths.locks_dir / "vault.lock.meta.json.999.1.tmp"
    tmp_file.write_text("{}", encoding="utf-8")

    rc_warn = cli_main(["--root", str(home), "doctor"])
    rep_warn = json.loads(capsys.readouterr().out)
    assert rc_warn == 0
    assert rep_warn["ok"] is True
    assert rep_warn["status"] == "warn"
    assert len(rep_warn["warnings"]) == 1

    rc_strict = cli_main(["--root", str(home), "doctor", "--strict"])
    _ = json.loads(capsys.readouterr().out)
    assert rc_strict == 1

    # Stale metadata referencing a non-existent PID triggers hard error (rc=1).
    meta_file = cfg.paths.locks_dir / "vault.lock.meta.json"
    meta_file.write_text(json.dumps({"pid": 99999999, "acquired_at": "2026-01-01T00:00:00Z"}), encoding="utf-8")

    rc_err = cli_main(["--root", str(home), "doctor"])
    rep_err = json.loads(capsys.readouterr().out)
    assert rc_err == 1
    assert rep_err["ok"] is False
    assert rep_err["status"] == "error"
    assert rep_err["checks"]["locks"]["ok"] is False
    assert len(rep_err["checks"]["locks"]["stale_meta_files"]) == 1


def test_doctor_reports_quick_check_failure(tmp_path: Path, monkeypatch) -> None:
    _home, _cfg, store, _prim, _fb, svc = _make_env(tmp_path)
    orig = store.inspect_health

    def _corrupt(**kwargs):
        res = orig(**kwargs)
        res["sqlite_quick_check"] = {"ok": False, "messages": ["row 1 missing from index"]}
        return res

    monkeypatch.setattr(store, "inspect_health", _corrupt)
    doc = svc.doctor(mcp_schema_summary=get_mcp_tools_schema_summary(svc.cfg, service=svc))
    assert doc["ok"] is False
    assert doc["status"] == "error"
    assert any("quick_check" in e for e in doc["errors"])


def test_doctor_is_strictly_read_only_on_uninitialized_root(tmp_path: Path, capsys) -> None:
    empty_root = tmp_path / "brand_new_empty"
    empty_root.mkdir()
    rc = cli_main(["--root", str(empty_root), "doctor"])
    rep = json.loads(capsys.readouterr().out)

    assert rc == 1
    assert rep["ok"] is False
    assert rep["checks"]["sqlite_quick_check"]["ok"] is False
    assert rep["checks"]["db_files"]["exists"] is False
    assert list(empty_root.iterdir()) == [], "doctor must never create directories or DB files"


def test_doctor_and_requeue_validate_max_attempts_and_surface_orphans(
    tmp_path: Path, capsys
) -> None:
    import os
    from agent_memory.locking import is_process_alive

    assert is_process_alive(os.getpid()) is True
    assert is_process_alive(99999999) is False
    assert is_process_alive(0) is False

    home, cfg, store, _prim, _fb, _svc = _make_env(tmp_path)
    with pytest.raises(ValueError, match="max_attempts must be >= 1"):
        store.inspect_health(max_attempts=0)

    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--root", str(home), "doctor", "--max-attempts", "-1"])
    assert exc_info.value.code == 2

    # Inject an orphan pending_embed row (disabling foreign keys temporarily to simulate corruption).
    prim_fp_id = cfg.primary_embed.to_fingerprint().fingerprint_id
    conn = store.connect()
    try:
        conn.execute("PRAGMA foreign_keys=OFF;")
        conn.execute(
            "INSERT INTO pending_embed (chunk_rowid, fingerprint, attempts, last_error, queued_at) "
            "VALUES (999999, ?, 12, 'orphan err', '2026-01-01T00:00:00Z')",
            (prim_fp_id,),
        )
    finally:
        conn.close()

    rc_doc = cli_main(["--root", str(home), "doctor"])
    rep_doc = json.loads(capsys.readouterr().out)
    assert rc_doc == 1
    assert rep_doc["checks"]["pending_embed"]["orphan_rows"] == 1
    assert rep_doc["checks"]["pending_embed"]["ok"] is False
    assert any("orphan" in e.lower() for e in rep_doc["errors"])

    rc_req = cli_main(["--root", str(home), "requeue-dead-letters", "--dry-run"])
    rep_req = json.loads(capsys.readouterr().out)
    assert rc_req == 0
    assert rep_req["requeued_count"] == 0
    assert rep_req["skipped_orphan_rows"] == 1
