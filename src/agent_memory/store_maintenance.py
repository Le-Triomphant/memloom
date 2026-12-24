"""SQLite operational diagnostics, orphan vector GC, dead-letter recovery, and storage compaction.

Deep L1 module with a narrow public surface and zero circular dependencies (depends only on L0):
- `SqliteConnectionProvider`: minimal connection protocol satisfied by `MemoryStore`
- `inspect_store_health(...)`: strict read-only integrity, dead-letter, local_only & orphan diagnostics
- `gc_orphan_vectors(...)`: safety-gated orphan vec0 table & embed_models garbage collection
- `requeue_dead_letters(...)`: dead-letter pending_embed reset with local_only & orphan guards
- `inspect_sqlite_storage(...)` / `compact_sqlite_storage(...)`: WAL checkpoint & VACUUM compaction
"""

from __future__ import annotations

import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Protocol

from agent_memory.config import AppConfig
from agent_memory.locking import acquire_db_lock, acquire_maintenance_lock
from agent_memory.migrations import CURRENT_DB_SCHEMA_VERSION, get_db_schema_version
from agent_memory.schema import EmbedRole, EmbeddingFingerprint, utc_now_iso

DEFAULT_MAX_EMBED_ATTEMPTS = 10
_VEC_TABLE_RE = re.compile(r"^vec_[pfa]_[0-9a-f]{12}$")


class SqliteConnectionProvider(Protocol):
    """Minimal protocol needed by SQLite maintenance operations without importing MemoryStore."""

    cfg: AppConfig

    def connect(self) -> sqlite3.Connection: ...

    def connect_readonly(self) -> sqlite3.Connection: ...


def _active_role_fingerprints(cfg: AppConfig) -> dict[EmbedRole, EmbeddingFingerprint]:
    active: dict[EmbedRole, EmbeddingFingerprint] = {
        "primary": cfg.primary_embed.to_fingerprint(),
    }
    if cfg.fallback_embed.enabled:
        active["offline_fallback"] = cfg.fallback_embed.to_fingerprint()
    return active


def _infer_role_from_vec_table(table_name: str) -> EmbedRole | None:
    if table_name.startswith("vec_p_"):
        return "primary"
    if table_name.startswith("vec_f_"):
        return "offline_fallback"
    if table_name.startswith("vec_a_"):
        return "archive"
    return None


def _is_valid_orphan_model_table(
    role: str,
    table_name: str,
    active_tables: set[str],
) -> tuple[bool, str | None]:
    if table_name in active_tables:
        return False, f"table '{table_name}' matches an active vector table"
    if not _VEC_TABLE_RE.fullmatch(table_name):
        return False, f"table '{table_name}' failed strict vec_[pfa]_<12hex> whitelist"
    inferred = _infer_role_from_vec_table(table_name)
    if inferred != role:
        return False, f"table '{table_name}' prefix role ({inferred}) != registered role ({role})"
    return True, None


def _scan_orphan_vectors_on_conn(cfg: AppConfig, conn: sqlite3.Connection) -> dict[str, Any]:
    """Pure read-only scan of active vector coverage and orphan vector tables / embed_models."""
    active_by_role = _active_role_fingerprints(cfg)
    active_fps = {fp.fingerprint_id for fp in active_by_role.values()}
    active_tables = {fp.table_name(role) for role, fp in active_by_role.items()}

    existing_tables = {
        str(r["name"])
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    item_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(items)").fetchall()}
    has_local_only = "local_only" in item_cols

    total_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
    if has_local_only:
        cloud_chunks = int(
            conn.execute(
                "SELECT COUNT(*) FROM chunks c JOIN items i ON i.id = c.item_id WHERE i.local_only = 0"
            ).fetchone()[0]
        )
    else:
        cloud_chunks = total_chunks

    active_coverage: dict[str, dict[str, Any]] = {}
    for role, fp in active_by_role.items():
        fp_id = fp.fingerprint_id
        tname = fp.table_name(role)
        table_exists = tname in existing_tables and bool(_VEC_TABLE_RE.fullmatch(tname))
        if role == "primary" and has_local_only:
            meta_cnt = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM chunk_embeddings ce
                    JOIN chunks c ON c.rowid = ce.chunk_rowid
                    JOIN items i ON i.id = c.item_id
                    WHERE ce.fingerprint = ? AND i.local_only = 0
                    """,
                    (fp_id,),
                ).fetchone()[0]
            )
            if table_exists:
                try:
                    emb_cnt = int(
                        conn.execute(
                            f"""
                            SELECT COUNT(*) FROM chunk_embeddings ce
                            JOIN {tname} v ON v.chunk_rowid = ce.chunk_rowid
                            JOIN chunks c ON c.rowid = ce.chunk_rowid
                            JOIN items i ON i.id = c.item_id
                            WHERE ce.fingerprint = ? AND i.local_only = 0
                            """,
                            (fp_id,),
                        ).fetchone()[0]
                    )
                except sqlite3.OperationalError:
                    emb_cnt = 0
            else:
                emb_cnt = 0
            denom = cloud_chunks
        else:
            meta_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM chunk_embeddings WHERE fingerprint = ?",
                    (fp_id,),
                ).fetchone()[0]
            )
            if table_exists:
                try:
                    emb_cnt = int(
                        conn.execute(
                            f"""
                            SELECT COUNT(*) FROM chunk_embeddings ce
                            JOIN {tname} v ON v.chunk_rowid = ce.chunk_rowid
                            WHERE ce.fingerprint = ?
                            """,
                            (fp_id,),
                        ).fetchone()[0]
                    )
                except sqlite3.OperationalError:
                    emb_cnt = 0
            else:
                emb_cnt = 0
            denom = total_chunks
        coverage = round(emb_cnt / denom, 4) if denom > 0 else 1.0
        active_coverage[role] = {
            "fingerprint": fp_id,
            "table_name": tname,
            "table_exists": table_exists,
            "embedded_chunks": emb_cnt,
            "metadata_chunks": meta_cnt,
            "missing_vec_rows": max(0, meta_cnt - emb_cnt),
            "expected_chunks": denom,
            "coverage": coverage,
        }

    model_rows = conn.execute(
        "SELECT fingerprint, role, table_name, model_id, target_dim, created_at FROM embed_models ORDER BY created_at ASC, fingerprint ASC"
    ).fetchall()
    registered_tables = {str(r["table_name"]) for r in model_rows}
    registered_fps = {str(r["fingerprint"]) for r in model_rows}

    orphan_models: list[dict[str, Any]] = []
    for r in model_rows:
        fp_id = str(r["fingerprint"])
        if fp_id in active_fps:
            continue
        tname = str(r["table_name"])
        vec_rows = 0
        table_exists = tname in existing_tables
        if table_exists and _VEC_TABLE_RE.fullmatch(tname):
            try:
                vec_rows = int(conn.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0])
            except sqlite3.OperationalError:
                vec_rows = 0
        ce_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM chunk_embeddings WHERE fingerprint = ?",
                (fp_id,),
            ).fetchone()[0]
        )
        pe_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM pending_embed WHERE fingerprint = ?",
                (fp_id,),
            ).fetchone()[0]
        )
        orphan_models.append(
            {
                "fingerprint": fp_id,
                "role": str(r["role"]),
                "table_name": tname,
                "model_id": str(r["model_id"]),
                "target_dim": int(r["target_dim"]),
                "created_at": str(r["created_at"]),
                "table_exists": table_exists,
                "vec_rows": vec_rows,
                "chunk_embeddings_rows": ce_cnt,
                "pending_embed_rows": pe_cnt,
            }
        )

    unregistered_vec_tables: list[dict[str, Any]] = []
    for tname in sorted(existing_tables):
        if not _VEC_TABLE_RE.fullmatch(tname):
            continue
        if tname in active_tables or tname in registered_tables:
            continue
        vec_rows = 0
        try:
            vec_rows = int(conn.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0])
        except sqlite3.OperationalError:
            vec_rows = 0
        unregistered_vec_tables.append(
            {
                "table_name": tname,
                "inferred_role": _infer_role_from_vec_table(tname),
                "vec_rows": vec_rows,
            }
        )

    pending_fp_rows = conn.execute(
        "SELECT fingerprint, COUNT(*) AS cnt FROM pending_embed GROUP BY fingerprint ORDER BY fingerprint ASC"
    ).fetchall()
    orphan_pending_fingerprints: list[dict[str, Any]] = []
    for r in pending_fp_rows:
        fp_id = str(r["fingerprint"])
        if fp_id not in active_fps and fp_id not in registered_fps:
            orphan_pending_fingerprints.append(
                {
                    "fingerprint": fp_id,
                    "pending_embed_rows": int(r["cnt"]),
                }
            )

    orphan_total = (
        len(orphan_models) + len(unregistered_vec_tables) + len(orphan_pending_fingerprints)
    )
    return {
        "active_models": active_coverage,
        "orphan_models": orphan_models,
        "unregistered_vec_tables": unregistered_vec_tables,
        "orphan_pending_fingerprints": orphan_pending_fingerprints,
        "orphan_total": orphan_total,
    }


def _partition_gc_candidates(
    scan: dict[str, Any],
    *,
    force: bool,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[str],
]:
    active_tables = {str(v["table_name"]) for v in scan["active_models"].values()}
    eligible_models: list[dict[str, Any]] = []
    blocked_models: list[dict[str, Any]] = []
    eligible_unreg: list[dict[str, Any]] = []
    blocked_unreg: list[dict[str, Any]] = []
    warnings: list[str] = []

    for m in scan["orphan_models"]:
        role = str(m["role"])
        tname = str(m["table_name"])
        valid, bad_reason = _is_valid_orphan_model_table(role, tname, active_tables)
        if not valid:
            blocked_models.append({**m, "block_reason": bad_reason})
            warnings.append(
                f"Skipped anomalous embed_models entry '{m['fingerprint']}' without deleting metadata: {bad_reason}."
            )
            continue
        act = scan["active_models"].get(role)
        if not force and act is not None and float(act["coverage"]) < 1.0:
            blocked_models.append({**m, "block_reason": "active_role_coverage_incomplete"})
            warnings.append(
                f"Skipped orphan {role} table '{tname}' because active {role} "
                f"coverage is {act['coverage'] * 100:.1f}% (< 100%); pass --force to override."
            )
        else:
            eligible_models.append(m)

    for u in scan["unregistered_vec_tables"]:
        role = u.get("inferred_role")
        tname = str(u["table_name"])
        act = scan["active_models"].get(role) if role else None
        if not force and act is not None and float(act["coverage"]) < 1.0:
            blocked_unreg.append({**u, "block_reason": "active_role_coverage_incomplete"})
            warnings.append(
                f"Skipped unregistered {role} table '{tname}' because active {role} "
                f"coverage is {act['coverage'] * 100:.1f}% (< 100%); pass --force to override."
            )
        else:
            eligible_unreg.append(u)

    return eligible_models, blocked_models, eligible_unreg, blocked_unreg, warnings


def inspect_store_health(
    provider: SqliteConnectionProvider,
    *,
    max_attempts: int = DEFAULT_MAX_EMBED_ATTEMPTS,
    sample_limit: int = 5,
) -> dict[str, Any]:
    """Run strict read-only SQLite integrity, dead-letter, local_only isolation, and file-size diagnostics."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    cfg = provider.cfg
    db_path = cfg.paths.db_path
    wal_path = Path(f"{db_path}-wal")
    shm_path = Path(f"{db_path}-shm")
    db_bytes = db_path.stat().st_size if db_path.is_file() else 0
    wal_bytes = wal_path.stat().st_size if wal_path.is_file() else 0
    shm_bytes = shm_path.stat().st_size if shm_path.is_file() else 0

    db_files = {
        "db_path": str(db_path),
        "exists": db_path.is_file(),
        "db_bytes": db_bytes,
        "wal_bytes": wal_bytes,
        "shm_bytes": shm_bytes,
        "total_bytes": db_bytes + wal_bytes + shm_bytes,
    }

    if not db_path.is_file():
        return {
            "sqlite_quick_check": {
                "ok": False,
                "messages": [f"Database file does not exist: {db_path}"],
            },
            "db_schema": {
                "current_version": None,
                "expected_version": CURRENT_DB_SCHEMA_VERSION,
                "ok": False,
            },
            "db_files": db_files,
            "pending_embed": {
                "max_attempts": max_attempts,
                "active_by_role": {},
                "dead_letters_by_role": {},
                "dead_letter_total": 0,
                "orphan_rows": 0,
                "dead_letter_samples": [],
                "ok": True,
            },
            "local_only_isolation": {
                "local_only_items": 0,
                "leaked_pending_embed": 0,
                "leaked_chunk_embeddings": 0,
                "leaked_vec_rows": 0,
                "leaked_vec_by_table": {},
                "leak_total": 0,
                "ok": True,
            },
            "orphan_vector_spaces": {
                "orphan_models": [],
                "unregistered_vec_tables": [],
                "orphan_pending_fingerprints": [],
                "orphan_total": 0,
                "ok": True,
            },
        }

    conn = provider.connect_readonly()
    try:
        qc_rows = [str(r[0]) for r in conn.execute("PRAGMA quick_check").fetchall()]
        qc_ok = bool(qc_rows) and all(v.lower() == "ok" for v in qc_rows)
        db_version = get_db_schema_version(conn)
        db_schema = {
            "current_version": db_version,
            "expected_version": CURRENT_DB_SCHEMA_VERSION,
            "ok": db_version == CURRENT_DB_SCHEMA_VERSION,
        }

        existing_tables = {
            str(r["name"])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        required_tables = {"items", "chunks", "embed_models", "chunk_embeddings", "pending_embed"}
        missing_tables = sorted(required_tables - existing_tables)
        if missing_tables:
            return {
                "sqlite_quick_check": {
                    "ok": False,
                    "messages": [
                        *qc_rows,
                        f"Missing required schema table(s): {', '.join(missing_tables)}",
                    ],
                },
                "db_schema": {
                    **db_schema,
                    "ok": False,
                    "missing_tables": missing_tables,
                },
                "db_files": db_files,
                "pending_embed": {
                    "max_attempts": max_attempts,
                    "active_by_role": {},
                    "dead_letters_by_role": {},
                    "dead_letter_total": 0,
                    "orphan_rows": 0,
                    "dead_letter_samples": [],
                    "ok": True,
                },
                "local_only_isolation": {
                    "local_only_items": 0,
                    "leaked_pending_embed": 0,
                    "leaked_chunk_embeddings": 0,
                    "leaked_vec_rows": 0,
                    "leaked_vec_by_table": {},
                    "leak_total": 0,
                    "ok": True,
                },
                "orphan_vector_spaces": {
                    "orphan_models": [],
                    "unregistered_vec_tables": [],
                    "orphan_pending_fingerprints": [],
                    "orphan_total": 0,
                    "ok": True,
                },
            }

        model_rows = conn.execute(
            "SELECT fingerprint, role, table_name FROM embed_models"
        ).fetchall()
        fp_to_role = {str(r["fingerprint"]): str(r["role"]) for r in model_rows}
        primary_fps = {str(r["fingerprint"]) for r in model_rows if str(r["role"]) == "primary"}
        primary_fps.add(cfg.primary_embed.to_fingerprint().fingerprint_id)

        active_by_role: dict[str, int] = {}
        dead_by_role: dict[str, int] = {}
        for r in model_rows:
            role = str(r["role"])
            active_by_role.setdefault(role, 0)
            dead_by_role.setdefault(role, 0)

        p_rows = conn.execute(
            """
            SELECT p.fingerprint,
                   SUM(CASE WHEN c.rowid IS NOT NULL AND i.id IS NOT NULL AND p.attempts < ? THEN 1 ELSE 0 END) AS active_cnt,
                   SUM(CASE WHEN c.rowid IS NOT NULL AND i.id IS NOT NULL AND p.attempts >= ? THEN 1 ELSE 0 END) AS dead_cnt,
                   SUM(CASE WHEN c.rowid IS NULL OR i.id IS NULL THEN 1 ELSE 0 END) AS orphan_cnt
            FROM pending_embed p
            LEFT JOIN chunks c ON c.rowid = p.chunk_rowid
            LEFT JOIN items i ON i.id = c.item_id
            GROUP BY p.fingerprint
            """,
            (max_attempts, max_attempts),
        ).fetchall()
        orphan_rows = 0
        for r in p_rows:
            fp = str(r["fingerprint"])
            role = fp_to_role.get(fp, "unknown")
            active_by_role[role] = active_by_role.get(role, 0) + int(r["active_cnt"] or 0)
            dead_by_role[role] = dead_by_role.get(role, 0) + int(r["dead_cnt"] or 0)
            orphan_rows += int(r["orphan_cnt"] or 0)

        dead_letter_total = sum(dead_by_role.values())
        item_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(items)").fetchall()}
        has_local_only = "local_only" in item_cols
        local_only_expr = "i.local_only" if has_local_only else "0"
        dead_samples_rows = conn.execute(
            f"""
            SELECT p.chunk_rowid, c.item_id, i.layer, {local_only_expr} AS local_only, p.fingerprint,
                   p.attempts, p.last_error, p.queued_at
            FROM pending_embed p
            LEFT JOIN chunks c ON c.rowid = p.chunk_rowid
            LEFT JOIN items i ON i.id = c.item_id
            WHERE p.attempts >= ? OR c.rowid IS NULL OR i.id IS NULL
            ORDER BY p.attempts DESC, p.queued_at ASC
            LIMIT ?
            """,
            (max_attempts, max(0, int(sample_limit))),
        ).fetchall()
        dead_samples = [
            {
                "chunk_rowid": int(r["chunk_rowid"]),
                "item_id": r["item_id"],
                "layer": r["layer"],
                "local_only": bool(r["local_only"]) if r["item_id"] is not None else None,
                "orphan": r["item_id"] is None,
                "role": fp_to_role.get(str(r["fingerprint"]), "unknown"),
                "fingerprint": str(r["fingerprint"]),
                "attempts": int(r["attempts"]),
                "last_error": r["last_error"],
                "queued_at": r["queued_at"],
            }
            for r in dead_samples_rows
        ]

        local_only_items = 0
        leaked_pending = 0
        leaked_meta = 0
        leaked_vec_by_table: dict[str, int] = {}
        if has_local_only:
            local_only_items = int(
                conn.execute("SELECT COUNT(*) FROM items WHERE local_only = 1").fetchone()[0]
            )
            prim_fp_list = sorted(primary_fps)
            if prim_fp_list:
                ph = ",".join("?" for _ in prim_fp_list)
                leaked_pending = int(
                    conn.execute(
                        f"""
                        SELECT COUNT(*)
                        FROM pending_embed p
                        JOIN chunks c ON c.rowid = p.chunk_rowid
                        JOIN items i ON i.id = c.item_id
                        WHERE p.fingerprint IN ({ph}) AND i.local_only = 1
                        """,
                        tuple(prim_fp_list),
                    ).fetchone()[0]
                )
                leaked_meta = int(
                    conn.execute(
                        f"""
                        SELECT COUNT(*)
                        FROM chunk_embeddings ce
                        JOIN chunks c ON c.rowid = ce.chunk_rowid
                        JOIN items i ON i.id = c.item_id
                        WHERE ce.fingerprint IN ({ph}) AND i.local_only = 1
                        """,
                        tuple(prim_fp_list),
                    ).fetchone()[0]
                )

            primary_tables: set[str] = {
                str(r["table_name"]) for r in model_rows if str(r["role"]) == "primary"
            }
            for tname in existing_tables:
                # Exclude sqlite-vec internal shadow tables (vec_p_<hash>_info, _chunks, _rowids, _vector_chunks00).
                if tname.startswith("vec_p_") and tname.count("_") == 2:
                    primary_tables.add(tname)

            for tname in sorted(primary_tables):
                if tname not in existing_tables:
                    continue
                try:
                    cnt = int(
                        conn.execute(
                            f"""
                            SELECT COUNT(*)
                            FROM {tname} v
                            JOIN chunks c ON c.rowid = v.chunk_rowid
                            JOIN items i ON i.id = c.item_id
                            WHERE i.local_only = 1
                            """
                        ).fetchone()[0]
                    )
                except sqlite3.OperationalError:
                    continue
                leaked_vec_by_table[tname] = cnt

        leaked_vec_rows = sum(leaked_vec_by_table.values())
        leak_total = leaked_pending + leaked_meta + leaked_vec_rows
        orphan_vec_info = _scan_orphan_vectors_on_conn(cfg, conn)

        return {
            "sqlite_quick_check": {
                "ok": qc_ok,
                "messages": qc_rows,
            },
            "db_schema": db_schema,
            "db_files": db_files,
            "pending_embed": {
                "max_attempts": max_attempts,
                "active_by_role": active_by_role,
                "dead_letters_by_role": dead_by_role,
                "dead_letter_total": dead_letter_total,
                "orphan_rows": orphan_rows,
                "dead_letter_samples": dead_samples,
                "ok": dead_letter_total == 0 and orphan_rows == 0,
            },
            "local_only_isolation": {
                "local_only_items": local_only_items,
                "leaked_pending_embed": leaked_pending,
                "leaked_chunk_embeddings": leaked_meta,
                "leaked_vec_rows": leaked_vec_rows,
                "leaked_vec_by_table": leaked_vec_by_table,
                "leak_total": leak_total,
                "ok": leak_total == 0,
            },
            "orphan_vector_spaces": {
                "orphan_models": orphan_vec_info["orphan_models"],
                "unregistered_vec_tables": orphan_vec_info["unregistered_vec_tables"],
                "orphan_pending_fingerprints": orphan_vec_info["orphan_pending_fingerprints"],
                "orphan_total": orphan_vec_info["orphan_total"],
                "ok": orphan_vec_info["orphan_total"] == 0,
            },
        }
    finally:
        conn.close()


def gc_orphan_vectors(
    provider: SqliteConnectionProvider,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """List and safely garbage-collect unreferenced orphan vec_* tables and embed_models rows.

    Safety gates:
    - Active role vec0 coverage (verified against actual vec0 rows, not metadata alone) < 1.0
      blocks same-role orphan cleanup unless `force=True`.
    - Anomalous `embed_models.table_name` failing whitelist or role-prefix validation is skipped
      intact (neither metadata nor table is deleted).
    """
    cfg = provider.cfg
    db_path = cfg.paths.db_path
    if dry_run:
        conn = provider.connect_readonly()
        try:
            scan = _scan_orphan_vectors_on_conn(cfg, conn)
        finally:
            conn.close()
        (
            eligible_models,
            blocked_models,
            eligible_unreg,
            blocked_unreg,
            warnings,
        ) = _partition_gc_candidates(scan, force=force)

        return {
            "dry_run": True,
            "force": force,
            "active_models": scan["active_models"],
            "orphan_models": eligible_models,
            "blocked_models": blocked_models,
            "unregistered_vec_tables": eligible_unreg,
            "blocked_unregistered_vec_tables": blocked_unreg,
            "orphan_pending_fingerprints": scan["orphan_pending_fingerprints"],
            "dropped_tables": [],
            "deleted_embed_models": 0,
            "deleted_chunk_embeddings": 0,
            "deleted_pending_embed": 0,
            "would_drop_tables": [
                *(m["table_name"] for m in eligible_models if m["table_exists"]),
                *(u["table_name"] for u in eligible_unreg),
            ],
            "would_delete_embed_models": len(eligible_models),
            "would_delete_chunk_embeddings": sum(
                int(m["chunk_embeddings_rows"]) for m in eligible_models
            ),
            "would_delete_pending_embed": sum(
                int(m["pending_embed_rows"]) for m in eligible_models
            )
            + sum(int(p["pending_embed_rows"]) for p in scan["orphan_pending_fingerprints"]),
            "warnings": warnings,
        }

    with (
        acquire_maintenance_lock(cfg.paths.locks_dir),
        acquire_db_lock(cfg.paths.locks_dir),
    ):
        db_bytes_before = db_path.stat().st_size if db_path.is_file() else 0
        conn = provider.connect()
        try:
            scan = _scan_orphan_vectors_on_conn(cfg, conn)
            (
                eligible_models,
                blocked_models,
                eligible_unreg,
                blocked_unreg,
                warnings,
            ) = _partition_gc_candidates(scan, force=force)

            dropped_tables: list[str] = []
            deleted_models = 0
            deleted_ce = 0
            deleted_pe = 0

            conn.execute("BEGIN")
            for m in eligible_models:
                fp_id = str(m["fingerprint"])
                tname = str(m["table_name"])
                cur_pe = conn.execute(
                    "DELETE FROM pending_embed WHERE fingerprint = ?",
                    (fp_id,),
                )
                deleted_pe += cur_pe.rowcount if cur_pe.rowcount >= 0 else 0
                cur_ce = conn.execute(
                    "DELETE FROM chunk_embeddings WHERE fingerprint = ?",
                    (fp_id,),
                )
                deleted_ce += cur_ce.rowcount if cur_ce.rowcount >= 0 else 0
                cur_em = conn.execute(
                    "DELETE FROM embed_models WHERE fingerprint = ?",
                    (fp_id,),
                )
                deleted_models += cur_em.rowcount if cur_em.rowcount >= 0 else 0
                if m["table_exists"]:
                    conn.execute(f"DROP TABLE IF EXISTS {tname}")
                    dropped_tables.append(tname)

            for u in eligible_unreg:
                tname = str(u["table_name"])
                if _VEC_TABLE_RE.fullmatch(tname):
                    conn.execute(f"DROP TABLE IF EXISTS {tname}")
                    dropped_tables.append(tname)

            for p in scan["orphan_pending_fingerprints"]:
                cur_pe = conn.execute(
                    "DELETE FROM pending_embed WHERE fingerprint = ?",
                    (str(p["fingerprint"]),),
                )
                deleted_pe += cur_pe.rowcount if cur_pe.rowcount >= 0 else 0

            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        db_bytes_after = db_path.stat().st_size if db_path.is_file() else 0
        return {
            "dry_run": False,
            "force": force,
            "active_models": scan["active_models"],
            "orphan_models": eligible_models,
            "blocked_models": blocked_models,
            "unregistered_vec_tables": eligible_unreg,
            "blocked_unregistered_vec_tables": blocked_unreg,
            "orphan_pending_fingerprints": scan["orphan_pending_fingerprints"],
            "dropped_tables": dropped_tables,
            "deleted_embed_models": deleted_models,
            "deleted_chunk_embeddings": deleted_ce,
            "deleted_pending_embed": deleted_pe,
            "db_bytes_before": db_bytes_before,
            "db_bytes_after": db_bytes_after,
            "warnings": warnings,
        }


def requeue_dead_letters(
    provider: SqliteConnectionProvider,
    *,
    role: str = "all",
    max_attempts: int = DEFAULT_MAX_EMBED_ATTEMPTS,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Reset dead-lettered pending_embed rows (attempts >= max_attempts) back to active queue."""
    if role not in {"all", "primary", "offline_fallback"}:
        raise ValueError(
            f"Unsupported role '{role}'; expected 'all', 'primary', or 'offline_fallback'."
        )
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    cfg = provider.cfg
    target_roles = {"primary", "offline_fallback"} if role == "all" else {role}
    now = utc_now_iso()

    def _collect(
        conn: sqlite3.Connection,
    ) -> tuple[list[tuple[int, str, str]], dict[str, int], int, int, int]:
        models = conn.execute("SELECT fingerprint, role FROM embed_models").fetchall()
        all_fp_to_role = {str(m["fingerprint"]): str(m["role"]) for m in models}
        fp_to_role = {fp: r for fp, r in all_fp_to_role.items() if r in target_roles}

        rows = conn.execute(
            """
            SELECT p.chunk_rowid, p.fingerprint, c.rowid AS valid_chunk, i.id AS valid_item, i.local_only
            FROM pending_embed p
            LEFT JOIN chunks c ON c.rowid = p.chunk_rowid
            LEFT JOIN items i ON i.id = c.item_id
            WHERE p.attempts >= ?
            ORDER BY p.queued_at ASC, p.chunk_rowid ASC
            """,
            (max_attempts,),
        ).fetchall()

        eligible: list[tuple[int, str, str]] = []
        by_role: dict[str, int] = {r: 0 for r in sorted(target_roles)}
        skipped_local_only_primary = 0
        skipped_orphan_rows = 0
        skipped_unknown_fingerprint = 0
        for r in rows:
            fp = str(r["fingerprint"])
            if fp not in all_fp_to_role:
                if role == "all":
                    skipped_unknown_fingerprint += 1
                continue
            if fp not in fp_to_role:
                continue
            if r["valid_chunk"] is None or r["valid_item"] is None:
                skipped_orphan_rows += 1
                continue
            r_role = fp_to_role[fp]
            if r_role == "primary" and bool(r["local_only"]):
                skipped_local_only_primary += 1
                continue
            eligible.append((int(r["chunk_rowid"]), fp, r_role))
            by_role[r_role] = by_role.get(r_role, 0) + 1
        return (
            eligible,
            by_role,
            skipped_local_only_primary,
            skipped_orphan_rows,
            skipped_unknown_fingerprint,
        )

    if dry_run:
        conn = provider.connect_readonly()
        try:
            (
                eligible,
                by_role,
                skipped_local_only_primary,
                skipped_orphan_rows,
                skipped_unknown_fingerprint,
            ) = _collect(conn)
            return {
                "role": role,
                "max_attempts": max_attempts,
                "dry_run": True,
                "requeued_count": len(eligible),
                "by_role": by_role,
                "skipped_local_only_primary": skipped_local_only_primary,
                "skipped_orphan_rows": skipped_orphan_rows,
                "skipped_unknown_fingerprint": skipped_unknown_fingerprint,
            }
        finally:
            conn.close()

    with acquire_db_lock(cfg.paths.locks_dir):
        conn = provider.connect()
        try:
            conn.execute("BEGIN")
            (
                eligible,
                by_role,
                skipped_local_only_primary,
                skipped_orphan_rows,
                skipped_unknown_fingerprint,
            ) = _collect(conn)
            for chunk_rowid, fp, _ in eligible:
                conn.execute(
                    """
                    UPDATE pending_embed
                    SET attempts = 0, last_error = NULL, queued_at = ?
                    WHERE chunk_rowid = ? AND fingerprint = ?
                    """,
                    (now, chunk_rowid, fp),
                )
            conn.execute("COMMIT")
            return {
                "role": role,
                "max_attempts": max_attempts,
                "dry_run": False,
                "requeued_count": len(eligible),
                "by_role": by_role,
                "skipped_local_only_primary": skipped_local_only_primary,
                "skipped_orphan_rows": skipped_orphan_rows,
                "skipped_unknown_fingerprint": skipped_unknown_fingerprint,
            }
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()


def _nearest_existing_dir(path: Path) -> Path:
    cur = path
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def _measure_storage_on_conn(db_path: Path, conn: sqlite3.Connection) -> dict[str, Any]:
    wal_path = Path(f"{db_path}-wal")
    shm_path = Path(f"{db_path}-shm")
    db_bytes = db_path.stat().st_size if db_path.is_file() else 0
    wal_bytes = wal_path.stat().st_size if wal_path.is_file() else 0
    shm_bytes = shm_path.stat().st_size if shm_path.is_file() else 0
    page_size = int(conn.execute("PRAGMA page_size").fetchone()[0])
    page_count = int(conn.execute("PRAGMA page_count").fetchone()[0])
    freelist_count = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
    freelist_ratio = round(freelist_count / page_count, 6) if page_count > 0 else 0.0
    reclaimable_bytes = freelist_count * page_size
    free_disk_bytes = int(shutil.disk_usage(_nearest_existing_dir(db_path.parent)).free)
    return {
        "exists": db_path.is_file(),
        "db_bytes": db_bytes,
        "wal_bytes": wal_bytes,
        "shm_bytes": shm_bytes,
        "total_bytes": db_bytes + wal_bytes + shm_bytes,
        "page_size": page_size,
        "page_count": page_count,
        "freelist_count": freelist_count,
        "freelist_ratio": freelist_ratio,
        "reclaimable_bytes": reclaimable_bytes,
        "free_disk_bytes": free_disk_bytes,
    }


def inspect_sqlite_storage(provider: SqliteConnectionProvider) -> dict[str, Any]:
    """Read-only inspection of SQLite file sizes, WAL bytes, freelist ratio, and free disk space."""
    db_path = provider.cfg.paths.db_path
    free_disk_bytes = int(shutil.disk_usage(_nearest_existing_dir(db_path.parent)).free)
    if not db_path.is_file():
        return {
            "exists": False,
            "db_bytes": 0,
            "wal_bytes": 0,
            "shm_bytes": 0,
            "total_bytes": 0,
            "page_size": 0,
            "page_count": 0,
            "freelist_count": 0,
            "freelist_ratio": 0.0,
            "reclaimable_bytes": 0,
            "free_disk_bytes": free_disk_bytes,
        }
    conn = provider.connect_readonly()
    try:
        return _measure_storage_on_conn(db_path, conn)
    finally:
        conn.close()


def compact_sqlite_storage(
    provider: SqliteConnectionProvider,
    *,
    run_wal_checkpoint: bool = True,
    run_vacuum: bool = False,
    wal_min_bytes: int = 8 * 1024 * 1024,
    vacuum_min_freelist_ratio: float = 0.20,
    vacuum_min_reclaimable_bytes: int = 8 * 1024 * 1024,
    vacuum_min_free_disk_ratio: float = 2.5,
    vacuum_min_free_disk_bytes: int = 128 * 1024 * 1024,
    dry_run: bool = False,
    force: bool = False,
    busy_timeout_ms: int = 5000,
    lock_timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Run threshold-gated WAL checkpoint (TRUNCATE) and optional disk-safe VACUUM.

    Enforces `maintenance -> db` lock ordering (reentrant when caller already holds `maintenance`)
    and never executes VACUUM inside a transaction or when free disk space is below the safety margin.
    """
    cfg = provider.cfg
    db_path = cfg.paths.db_path
    warnings: list[str] = []

    if dry_run or not db_path.is_file():
        before = inspect_sqlite_storage(provider)
        if not before["exists"]:
            return {
                "dry_run": dry_run,
                "force": force,
                "before": before,
                "after": before,
                "wal_checkpoint_due": False,
                "wal_checkpoint_ran": False,
                "wal_checkpoint_busy": False,
                "wal_checkpoint_result": None,
                "wal_skipped_reason": "db_not_found",
                "vacuum_due": False,
                "vacuum_ran": False,
                "vacuum_busy": False,
                "vacuum_skipped_reason": "db_not_found",
                "required_free_disk_bytes": 0,
                "bytes_reclaimed": 0,
                "warnings": warnings,
            }

        wal_due = bool(run_wal_checkpoint and (force or before["wal_bytes"] >= wal_min_bytes))
        wal_skip = None if wal_due else ("disabled" if not run_wal_checkpoint else "below_threshold")

        required_free = max(
            int(before["db_bytes"] * vacuum_min_free_disk_ratio),
            int(vacuum_min_free_disk_bytes),
        )
        vacuum_due = False
        vacuum_skip: str | None = None
        if not run_vacuum:
            vacuum_skip = "disabled"
        elif before["free_disk_bytes"] < required_free:
            vacuum_skip = "insufficient_disk_space"
            warnings.append(
                f"Skipped SQLite VACUUM: free disk space ({before['free_disk_bytes']} bytes) "
                f"< required safety margin ({required_free} bytes)."
            )
        elif not force and (
            before["freelist_ratio"] < vacuum_min_freelist_ratio
            or before["reclaimable_bytes"] < vacuum_min_reclaimable_bytes
        ):
            vacuum_skip = "below_threshold"
        else:
            vacuum_due = True

        return {
            "dry_run": True,
            "force": force,
            "before": before,
            "after": before,
            "wal_checkpoint_due": wal_due,
            "wal_checkpoint_ran": False,
            "wal_checkpoint_busy": False,
            "wal_checkpoint_result": None,
            "wal_skipped_reason": wal_skip,
            "vacuum_due": vacuum_due,
            "vacuum_ran": False,
            "vacuum_busy": False,
            "vacuum_skipped_reason": vacuum_skip,
            "required_free_disk_bytes": required_free,
            "bytes_reclaimed": 0,
            "warnings": warnings,
        }

    with (
        acquire_maintenance_lock(cfg.paths.locks_dir, timeout_s=lock_timeout_s),
        acquire_db_lock(cfg.paths.locks_dir, timeout_s=lock_timeout_s),
    ):
        conn = provider.connect()
        try:
            conn.execute(f"PRAGMA busy_timeout={max(100, int(busy_timeout_ms))};")
            before = _measure_storage_on_conn(db_path, conn)

            wal_due = bool(run_wal_checkpoint and (force or before["wal_bytes"] >= wal_min_bytes))
            wal_ran = False
            wal_busy = False
            wal_result: dict[str, int] | None = None
            wal_skip: str | None = (
                None if wal_due else ("disabled" if not run_wal_checkpoint else "below_threshold")
            )

            if wal_due:
                try:
                    row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                    if row is not None:
                        wal_result = {
                            "busy": int(row[0]),
                            "log": int(row[1]),
                            "checkpointed": int(row[2]),
                        }
                        if wal_result["busy"] > 0:
                            wal_busy = True
                            wal_ran = False
                            wal_skip = "wal_busy"
                            warnings.append(
                                "SQLite WAL checkpoint(TRUNCATE) incomplete due to active reader(s) "
                                f"(busy={wal_result['busy']}, checkpointed={wal_result['checkpointed']}/{wal_result['log']})."
                            )
                        else:
                            wal_ran = True
                    else:
                        wal_ran = True
                except sqlite3.OperationalError as exc:
                    wal_busy = True
                    wal_ran = False
                    wal_skip = "db_busy"
                    warnings.append(f"SQLite WAL checkpoint skipped due to busy/lock error: {exc}")

            # Re-measure after WAL checkpoint before evaluating VACUUM thresholds & disk margin.
            mid = _measure_storage_on_conn(db_path, conn)
            required_free = max(
                int(mid["db_bytes"] * vacuum_min_free_disk_ratio),
                int(vacuum_min_free_disk_bytes),
            )
            vacuum_due = False
            vacuum_ran = False
            vacuum_busy = False
            vacuum_skip: str | None = None

            if not run_vacuum:
                vacuum_skip = "disabled"
            elif mid["free_disk_bytes"] < required_free:
                vacuum_skip = "insufficient_disk_space"
                warnings.append(
                    f"Blocked SQLite VACUUM: free disk space ({mid['free_disk_bytes']} bytes) "
                    f"< required safety margin ({required_free} bytes)."
                )
            elif not force and (
                mid["freelist_ratio"] < vacuum_min_freelist_ratio
                or mid["reclaimable_bytes"] < vacuum_min_reclaimable_bytes
            ):
                vacuum_skip = "below_threshold"
            else:
                vacuum_due = True
                try:
                    conn.execute("VACUUM")
                    vacuum_ran = True
                    # Truncate any residual WAL frames created during VACUUM commit.
                    try:
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    except sqlite3.OperationalError:
                        pass
                except sqlite3.OperationalError as exc:
                    vacuum_busy = True
                    vacuum_skip = "db_busy"
                    warnings.append(f"SQLite VACUUM skipped due to concurrent busy/lock error: {exc}")

            after = _measure_storage_on_conn(db_path, conn)
            bytes_reclaimed = max(0, int(before["total_bytes"]) - int(after["total_bytes"]))
            return {
                "dry_run": False,
                "force": force,
                "before": before,
                "after": after,
                "wal_checkpoint_due": wal_due,
                "wal_checkpoint_ran": wal_ran,
                "wal_checkpoint_busy": wal_busy,
                "wal_checkpoint_result": wal_result,
                "wal_skipped_reason": wal_skip,
                "vacuum_due": vacuum_due,
                "vacuum_ran": vacuum_ran,
                "vacuum_busy": vacuum_busy,
                "vacuum_skipped_reason": vacuum_skip,
                "required_free_disk_bytes": required_free,
                "bytes_reclaimed": bytes_reclaimed,
                "warnings": warnings,
            }
        finally:
            conn.close()
