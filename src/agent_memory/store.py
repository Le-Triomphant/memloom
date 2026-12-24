"""SQLite + FTS5 (unicode61 + trigram) + sqlite-vec derived cache store and deterministic rebuilder."""

from __future__ import annotations

import json
import sqlite3
import struct
from dataclasses import dataclass, field
from typing import Any, Sequence
from urllib.parse import quote

import sqlite_vec  # type: ignore[import-untyped]

from agent_memory.config import AppConfig, ensure_directories
from agent_memory.locking import (
    acquire_db_lock,
    acquire_maintenance_lock,
    acquire_vault_lock,
)
from agent_memory.migrations import (
    CURRENT_DB_SCHEMA_VERSION,
    SchemaVersionTooNewError,
    get_db_schema_version,
    migrate_sqlite,
)
from agent_memory.schema import (
    DEFAULT_SCOPE,
    ConsolidationRun,
    EmbedRole,
    EmbeddingFingerprint,
    MemoryItem,
    ReviewQueueEntry,
    compute_content_hash,
    normalize_scope,
    normalize_validity_timestamp,
    trust_level_for_layer,
    utc_now_iso,
)
from agent_memory.store_maintenance import (
    DEFAULT_MAX_EMBED_ATTEMPTS,
    compact_sqlite_storage,
    gc_orphan_vectors,
    inspect_sqlite_storage,
    inspect_store_health,
    requeue_dead_letters as _requeue_dead_letters,
)
from agent_memory.tokenizer import (
    build_fts_query,
    chunk_text,
    estimate_tokens,
    segment_for_fts,
)
from agent_memory.vault_io import load_vault_state

_DDL_CORE = """
CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY,
    layer TEXT NOT NULL CHECK (layer IN ('working','episodic','semantic','procedural')),
    source_agent TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    l0_summary TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'raw',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    supersedes_id TEXT,
    content_hash TEXT NOT NULL,
    trust_level TEXT NOT NULL DEFAULT 'untrusted_memory'
        CHECK (trust_level IN ('untrusted_memory','procedural_rule')),
    local_only INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0,
    confidence REAL,
    archived_at TEXT,
    scope TEXT NOT NULL DEFAULT 'global',
    valid_from TEXT,
    valid_to TEXT
);

CREATE INDEX IF NOT EXISTS idx_items_layer_status ON items(layer, status);
CREATE INDEX IF NOT EXISTS idx_items_updated ON items(updated_at DESC);

CREATE TABLE IF NOT EXISTS chunks (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    chunk_idx INTEGER NOT NULL,
    raw_text TEXT NOT NULL,
    segmented_text TEXT NOT NULL,
    token_est INTEGER NOT NULL,
    chunk_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_item ON chunks(item_id, chunk_idx);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(chunk_hash);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    segmented_text,
    content='chunks',
    content_rowid='rowid',
    tokenize='unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_trigram_fts USING fts5(
    raw_text,
    content='chunks',
    content_rowid='rowid',
    tokenize='trigram'
);

CREATE TABLE IF NOT EXISTS embed_models (
    fingerprint TEXT PRIMARY KEY,
    role TEXT NOT NULL CHECK (role IN ('primary','offline_fallback','archive')),
    table_name TEXT UNIQUE NOT NULL,
    model_id TEXT NOT NULL,
    target_dim INTEGER NOT NULL,
    supports_mrl INTEGER NOT NULL,
    normalized INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_rowid INTEGER NOT NULL REFERENCES chunks(rowid) ON DELETE CASCADE,
    fingerprint TEXT NOT NULL REFERENCES embed_models(fingerprint) ON DELETE CASCADE,
    chunk_hash TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (chunk_rowid, fingerprint)
);

CREATE TABLE IF NOT EXISTS pending_embed (
    chunk_rowid INTEGER NOT NULL REFERENCES chunks(rowid) ON DELETE CASCADE,
    fingerprint TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    queued_at TEXT NOT NULL,
    PRIMARY KEY (chunk_rowid, fingerprint)
);

CREATE TABLE IF NOT EXISTS consolidation_runs (
    run_id TEXT PRIMARY KEY,
    trigger_reason TEXT NOT NULL,
    model_id TEXT NOT NULL,
    items_in INTEGER NOT NULL,
    items_out INTEGER NOT NULL,
    review_created INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    error TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    git_commit_before TEXT,
    git_commit_after TEXT
);

CREATE TABLE IF NOT EXISTS review_queue (
    id TEXT PRIMARY KEY,
    action_type TEXT NOT NULL,
    target_item_id TEXT,
    proposed_json TEXT NOT NULL,
    evidence_ids_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    decided_at TEXT,
    decided_by TEXT,
    decision_note TEXT
);

CREATE TABLE IF NOT EXISTS item_usage (
    item_id TEXT PRIMARY KEY,
    hit_count INTEGER NOT NULL DEFAULT 0,
    last_hit_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_item_usage_last_hit ON item_usage(last_hit_at ASC);
"""


def _exec_ddl_in_tx(conn: sqlite3.Connection, ddl_sql: str) -> None:
    """Execute semicolon-separated DDL statements inside an active transaction without executescript's implicit commit."""
    buf = ""
    for line in ddl_sql.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            stmt = buf.strip()
            if stmt:
                conn.execute(stmt)
            buf = ""
    if buf.strip():
        conn.execute(buf.strip())


def _build_scope_filter(
    scope: str | None,
    *,
    strict_scope: bool = False,
) -> tuple[str, list[Any]]:
    if scope is None:
        return "", []
    norm = normalize_scope(scope)
    if strict_scope or norm == DEFAULT_SCOPE:
        return " AND i.scope = ?", [norm]
    return " AND i.scope IN (?, ?)", [norm, DEFAULT_SCOPE]


def _build_validity_filter(
    include_expired: bool,
    as_of: str | None = None,
) -> tuple[str, list[Any]]:
    if include_expired:
        return "", []
    ref_ts = normalize_validity_timestamp(as_of) if as_of is not None else utc_now_iso()
    return (
        " AND (i.valid_from IS NULL OR i.valid_from <= ?) "
        "AND (i.valid_to IS NULL OR i.valid_to >= ?)",
        [ref_ts, ref_ts],
    )


def pack_vector(vec: Sequence[float]) -> bytes:
    """Pack float sequence into little-endian float32 bytes for sqlite-vec."""
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


@dataclass(frozen=True)
class FtsCandidate:
    chunk_rowid: int
    item_id: str
    chunk_idx: int
    raw_text: str
    bm25_score: float
    matched_via: str


@dataclass(frozen=True)
class VectorCandidate:
    chunk_rowid: int
    item_id: str
    chunk_idx: int
    raw_text: str
    distance: float


@dataclass
class RebuildReport:
    items_indexed: int = 0
    chunks_indexed: int = 0
    vectors_reused: int = 0
    pending_queued: int = 0
    runs_projected: int = 0
    reviews_projected: int = 0
    warnings: list[str] = field(default_factory=list)


class VectorDimensionMismatchError(ValueError):
    """Raised when a vector does not match the registered vec0 table dimension or fingerprint."""


class MemoryStore:
    """SQLite derived cache store with WAL, dual FTS5, and strict fingerprint-isolated vec0 tables."""

    def __init__(self, cfg: AppConfig, *, ensure_dirs: bool = True) -> None:
        self.cfg = cfg
        if ensure_dirs:
            ensure_directories(cfg)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.cfg.paths.db_path),
            timeout=10.0,
            isolation_level=None,  # Explicit transactions
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return conn

    def connect_readonly(self) -> sqlite3.Connection:
        """Open an existing SQLite database in strict read-only mode without creating files or mutating PRAGMAs."""
        db_path = self.cfg.paths.db_path.resolve()
        if not db_path.is_file():
            raise FileNotFoundError(f"SQLite database not found: {db_path}")
        uri = f"file:{quote(db_path.as_posix(), safe='/:')}?mode=ro"
        conn = sqlite3.connect(
            uri,
            uri=True,
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return conn

    def _ensure_migrations(self, conn: sqlite3.Connection) -> list[int]:
        """Run ordered PRAGMA user_version migrations via the dedicated migrations module."""
        return migrate_sqlite(conn)

    def _assert_supported_db_version(self, conn: sqlite3.Connection) -> int:
        ver = get_db_schema_version(conn)
        if ver < 0:
            raise ValueError(f"Invalid negative SQLite PRAGMA user_version: {ver}")
        if ver > CURRENT_DB_SCHEMA_VERSION:
            raise SchemaVersionTooNewError(
                f"SQLite database user_version ({ver}) is newer than supported version "
                f"({CURRENT_DB_SCHEMA_VERSION}); upgrade agent-memory before opening this database."
            )
        return ver

    def initialize(self) -> None:
        """Create core tables, run ordered PRAGMA user_version migrations, and register fingerprints atomically."""
        with acquire_db_lock(self.cfg.paths.locks_dir):
            conn = self.connect()
            try:
                self._assert_supported_db_version(conn)
                conn.execute("BEGIN")
                _exec_ddl_in_tx(conn, _DDL_CORE)
                self._ensure_migrations(conn)
                self.ensure_embed_model(conn, self.cfg.primary_embed.to_fingerprint(), "primary")
                if self.cfg.fallback_embed.enabled:
                    self.ensure_embed_model(
                        conn, self.cfg.fallback_embed.to_fingerprint(), "offline_fallback"
                    )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def ensure_embed_model(
        self,
        conn: sqlite3.Connection,
        fp: EmbeddingFingerprint,
        role: EmbedRole,
    ) -> str:
        """Register fingerprint + create isolated vec0 table if absent. Rejects dimension/role conflicts."""
        fp_id = fp.fingerprint_id
        if fp_id == self.cfg.primary_embed.to_fingerprint().fingerprint_id and role != "primary":
            raise VectorDimensionMismatchError(
                f"Configured primary cloud fingerprint {fp_id} cannot be registered under role '{role}'"
            )
        table_name = fp.table_name(role)
        row = conn.execute(
            "SELECT role, table_name, target_dim, supports_mrl FROM embed_models WHERE fingerprint = ?",
            (fp_id,),
        ).fetchone()
        if row is not None:
            if int(row["target_dim"]) != fp.target_dim:
                raise VectorDimensionMismatchError(
                    f"Fingerprint {fp_id} dimension conflict: registered={row['target_dim']} vs {fp.target_dim}"
                )
            if row["table_name"] != table_name:
                raise VectorDimensionMismatchError(
                    f"Fingerprint {fp_id} role/table conflict: registered={row['table_name']} vs {table_name}"
                )
            return str(row["table_name"])

        conn.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS {table_name} "
            f"USING vec0(chunk_rowid INTEGER PRIMARY KEY, embedding float[{int(fp.target_dim)}])"
        )
        conn.execute(
            """
            INSERT INTO embed_models
                (fingerprint, role, table_name, model_id, target_dim, supports_mrl, normalized, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fp_id,
                role,
                table_name,
                fp.model_id,
                fp.target_dim,
                int(fp.supports_mrl),
                int(fp.normalized),
                utc_now_iso(),
            ),
        )
        return table_name

    def _primary_fingerprints_on_conn(self, conn: sqlite3.Connection) -> set[str]:
        prim_fps = {self.cfg.primary_embed.to_fingerprint().fingerprint_id}
        rows = conn.execute(
            "SELECT fingerprint FROM embed_models WHERE role = 'primary'"
        ).fetchall()
        for r in rows:
            prim_fps.add(str(r["fingerprint"]))
        return prim_fps

    def _purge_primary_for_item(self, conn: sqlite3.Connection, item_id: str) -> None:
        prim_models = conn.execute(
            "SELECT fingerprint, table_name FROM embed_models WHERE role = 'primary'"
        ).fetchall()
        if not prim_models:
            return
        rids = [
            int(r["rowid"])
            for r in conn.execute("SELECT rowid FROM chunks WHERE item_id = ?", (item_id,)).fetchall()
        ]
        if not rids:
            return
        placeholders = ",".join("?" for _ in rids)
        for m in prim_models:
            fp_id = str(m["fingerprint"])
            tname = str(m["table_name"])
            conn.execute(
                f"DELETE FROM pending_embed WHERE fingerprint = ? AND chunk_rowid IN ({placeholders})",
                (fp_id, *rids),
            )
            conn.execute(
                f"DELETE FROM chunk_embeddings WHERE fingerprint = ? AND chunk_rowid IN ({placeholders})",
                (fp_id, *rids),
            )
            conn.execute(
                f"DELETE FROM {tname} WHERE chunk_rowid IN ({placeholders})",
                tuple(rids),
            )

    def _delete_item_chunks(self, conn: sqlite3.Connection, item_id: str) -> None:
        rows = conn.execute(
            "SELECT rowid, raw_text, segmented_text FROM chunks WHERE item_id = ?",
            (item_id,),
        ).fetchall()
        if not rows:
            return
        vec_tables = [
            str(r["table_name"])
            for r in conn.execute("SELECT table_name FROM embed_models").fetchall()
        ]
        for r in rows:
            rid = int(r["rowid"])
            conn.execute(
                "INSERT INTO chunks_fts(chunks_fts, rowid, segmented_text) VALUES('delete', ?, ?)",
                (rid, r["segmented_text"]),
            )
            conn.execute(
                "INSERT INTO chunks_trigram_fts(chunks_trigram_fts, rowid, raw_text) VALUES('delete', ?, ?)",
                (rid, r["raw_text"]),
            )
            for vt in vec_tables:
                conn.execute(f"DELETE FROM {vt} WHERE chunk_rowid = ?", (rid,))
        conn.execute("DELETE FROM chunks WHERE item_id = ?", (item_id,))

    def upsert_item_in_tx(
        self,
        conn: sqlite3.Connection,
        item: MemoryItem,
        raw_content: str,
        *,
        queue_fingerprints: Sequence[str] = (),
        reusable_vectors: dict[tuple[str, str], tuple[str, bytes]] | None = None,
    ) -> tuple[list[int], int]:
        """Insert or update an item and its chunks inside an active transaction.

        Returns (chunk_rowids, vectors_reused_count).
        """
        existing = conn.execute(
            "SELECT content_hash FROM items WHERE id = ?",
            (item.id,),
        ).fetchone()

        conn.execute(
            """
            INSERT INTO items
                (id, layer, source_agent, source_ref, title, l0_summary, tags_json,
                 status, created_at, updated_at, supersedes_id, content_hash, trust_level,
                 local_only, pinned, confidence, archived_at, scope, valid_from, valid_to)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                layer=excluded.layer,
                source_agent=excluded.source_agent,
                source_ref=excluded.source_ref,
                title=excluded.title,
                l0_summary=excluded.l0_summary,
                tags_json=excluded.tags_json,
                status=excluded.status,
                updated_at=excluded.updated_at,
                supersedes_id=excluded.supersedes_id,
                content_hash=excluded.content_hash,
                trust_level=excluded.trust_level,
                local_only=excluded.local_only,
                pinned=excluded.pinned,
                confidence=excluded.confidence,
                archived_at=excluded.archived_at,
                scope=excluded.scope,
                valid_from=excluded.valid_from,
                valid_to=excluded.valid_to
            """,
            (
                item.id,
                item.layer,
                item.source_agent,
                item.source_ref,
                item.title,
                item.l0_summary,
                json.dumps(item.tags, ensure_ascii=False),
                item.status,
                item.created_at,
                item.updated_at,
                item.supersedes_id,
                item.content_hash,
                item.trust_level,
                int(item.local_only),
                int(item.pinned),
                item.confidence,
                item.archived_at,
                item.scope,
                item.valid_from,
                item.valid_to,
            ),
        )

        # Hard privacy boundary: a local_only item must NEVER queue or reuse primary cloud fingerprints.
        effective_queue_fps: list[str]
        if item.local_only:
            prim_fps = self._primary_fingerprints_on_conn(conn)
            effective_queue_fps = [fp for fp in queue_fingerprints if fp not in prim_fps]
        else:
            effective_queue_fps = list(queue_fingerprints)

        # If content is unchanged and chunks already exist, keep existing chunks & vectors intact.
        if existing is not None and existing["content_hash"] == item.content_hash:
            if item.local_only:
                self._purge_primary_for_item(conn, item.id)
            existing_rows = conn.execute(
                "SELECT rowid, chunk_hash FROM chunks WHERE item_id = ? ORDER BY chunk_idx",
                (item.id,),
            ).fetchall()
            if existing_rows:
                rowids = [int(r["rowid"]) for r in existing_rows]
                now = utc_now_iso()
                for rid, r in zip(rowids, existing_rows):
                    for fp_id in effective_queue_fps:
                        has_emb = conn.execute(
                            "SELECT 1 FROM chunk_embeddings WHERE chunk_rowid=? AND fingerprint=? AND chunk_hash=?",
                            (rid, fp_id, r["chunk_hash"]),
                        ).fetchone()
                        if not has_emb:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO pending_embed (chunk_rowid, fingerprint, queued_at)
                                VALUES (?, ?, ?)
                                """,
                                (rid, fp_id, now),
                            )
                return rowids, 0

        self._delete_item_chunks(conn, item.id)

        full_text = f"{item.title}\n{raw_content}".strip() if item.title else raw_content.strip()
        pieces = chunk_text(
            full_text,
            max_chars=self.cfg.retrieval.chunk_max_chars,
            overlap_chars=self.cfg.retrieval.chunk_overlap_chars,
        )
        if not pieces:
            pieces = [full_text or item.id]

        rowids: list[int] = []
        reused = 0
        now = utc_now_iso()
        for idx, piece in enumerate(pieces):
            seg = segment_for_fts(piece)
            tok_est = estimate_tokens(piece)
            c_hash = compute_content_hash(piece)
            cur = conn.execute(
                """
                INSERT INTO chunks (item_id, chunk_idx, raw_text, segmented_text, token_est, chunk_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (item.id, idx, piece, seg, tok_est, c_hash, item.created_at),
            )
            rid = int(cur.lastrowid)
            rowids.append(rid)
            conn.execute(
                "INSERT INTO chunks_fts(rowid, segmented_text) VALUES (?, ?)",
                (rid, seg),
            )
            conn.execute(
                "INSERT INTO chunks_trigram_fts(rowid, raw_text) VALUES (?, ?)",
                (rid, piece),
            )
            for fp_id in effective_queue_fps:
                if reusable_vectors and (c_hash, fp_id) in reusable_vectors:
                    table_name, blob = reusable_vectors[(c_hash, fp_id)]
                    conn.execute(
                        f"INSERT OR REPLACE INTO {table_name}(chunk_rowid, embedding) VALUES (?, ?)",
                        (rid, blob),
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO chunk_embeddings (chunk_rowid, fingerprint, chunk_hash, updated_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (rid, fp_id, c_hash, now),
                    )
                    reused += 1
                else:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO pending_embed (chunk_rowid, fingerprint, queued_at)
                        VALUES (?, ?, ?)
                        """,
                        (rid, fp_id, now),
                    )
        return rowids, reused

    def upsert_item(
        self,
        item: MemoryItem,
        raw_content: str,
        *,
        queue_fingerprints: Sequence[str] | None = None,
    ) -> list[int]:
        """Thread/process-safe single item projection into SQLite."""
        fps = (
            list(queue_fingerprints)
            if queue_fingerprints is not None
            else self.configured_fingerprints(local_only=item.local_only)
        )
        with acquire_db_lock(self.cfg.paths.locks_dir):
            conn = self.connect()
            try:
                conn.execute("BEGIN")
                rowids, _ = self.upsert_item_in_tx(conn, item, raw_content, queue_fingerprints=fps)
                conn.execute("COMMIT")
                return rowids
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def configured_fingerprints(self, *, local_only: bool = False) -> list[str]:
        fps: list[str] = []
        if not local_only:
            fps.append(self.cfg.primary_embed.to_fingerprint().fingerprint_id)
        if self.cfg.fallback_embed.enabled:
            fps.append(self.cfg.fallback_embed.to_fingerprint().fingerprint_id)
        return fps

    def upsert_chunk_vector(
        self,
        chunk_rowid: int,
        chunk_hash: str,
        fp: EmbeddingFingerprint,
        role: EmbedRole,
        vector: Sequence[float],
    ) -> None:
        """Store a single validated vector in its strictly isolated vec0 table."""
        if len(vector) != fp.target_dim:
            raise VectorDimensionMismatchError(
                f"Vector length {len(vector)} != target_dim {fp.target_dim} for {fp.fingerprint_id}"
            )
        blob = pack_vector(vector)
        with acquire_db_lock(self.cfg.paths.locks_dir):
            conn = self.connect()
            try:
                conn.execute("BEGIN")
                table_name = self.ensure_embed_model(conn, fp, role)
                is_primary_fp = role == "primary" or fp.fingerprint_id in self._primary_fingerprints_on_conn(conn)
                row = conn.execute(
                    """
                    SELECT c.chunk_hash, i.local_only
                    FROM chunks c
                    JOIN items i ON i.id = c.item_id
                    WHERE c.rowid = ?
                    """,
                    (chunk_rowid,),
                ).fetchone()
                if row is None or row["chunk_hash"] != chunk_hash or (
                    is_primary_fp and bool(row["local_only"])
                ):
                    # Stale chunk or local_only item blocked from primary cloud vector table.
                    conn.execute(
                        "DELETE FROM pending_embed WHERE chunk_rowid = ? AND fingerprint = ?",
                        (chunk_rowid, fp.fingerprint_id),
                    )
                    conn.execute("COMMIT")
                    return
                conn.execute(
                    f"INSERT OR REPLACE INTO {table_name}(chunk_rowid, embedding) VALUES (?, ?)",
                    (chunk_rowid, blob),
                )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunk_embeddings (chunk_rowid, fingerprint, chunk_hash, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (chunk_rowid, fp.fingerprint_id, chunk_hash, utc_now_iso()),
                )
                conn.execute(
                    "DELETE FROM pending_embed WHERE chunk_rowid = ? AND fingerprint = ?",
                    (chunk_rowid, fp.fingerprint_id),
                )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def upsert_chunk_vectors_batch(
        self,
        entries: Sequence[tuple[int, str, Sequence[float]]],
        fp: EmbeddingFingerprint,
        role: EmbedRole,
    ) -> int:
        """Batch-write validated vectors for one fingerprint inside a single DB transaction."""
        if not entries:
            return 0
        for _, _, vec in entries:
            if len(vec) != fp.target_dim:
                raise VectorDimensionMismatchError(
                    f"Vector length {len(vec)} != target_dim {fp.target_dim} for {fp.fingerprint_id}"
                )
        written = 0
        now = utc_now_iso()
        with acquire_db_lock(self.cfg.paths.locks_dir):
            conn = self.connect()
            try:
                conn.execute("BEGIN")
                table_name = self.ensure_embed_model(conn, fp, role)
                is_primary_fp = role == "primary" or fp.fingerprint_id in self._primary_fingerprints_on_conn(conn)
                for chunk_rowid, chunk_hash, vec in entries:
                    row = conn.execute(
                        """
                        SELECT c.chunk_hash, i.local_only
                        FROM chunks c
                        JOIN items i ON i.id = c.item_id
                        WHERE c.rowid = ?
                        """,
                        (chunk_rowid,),
                    ).fetchone()
                    if row is None or row["chunk_hash"] != chunk_hash or (
                        is_primary_fp and bool(row["local_only"])
                    ):
                        conn.execute(
                            "DELETE FROM pending_embed WHERE chunk_rowid = ? AND fingerprint = ?",
                            (chunk_rowid, fp.fingerprint_id),
                        )
                        continue
                    conn.execute(
                        f"INSERT OR REPLACE INTO {table_name}(chunk_rowid, embedding) VALUES (?, ?)",
                        (chunk_rowid, pack_vector(vec)),
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO chunk_embeddings (chunk_rowid, fingerprint, chunk_hash, updated_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (chunk_rowid, fp.fingerprint_id, chunk_hash, now),
                    )
                    conn.execute(
                        "DELETE FROM pending_embed WHERE chunk_rowid = ? AND fingerprint = ?",
                        (chunk_rowid, fp.fingerprint_id),
                    )
                    written += 1
                conn.execute("COMMIT")
                return written
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def record_pending_error(self, chunk_rowids: Sequence[int], fingerprint: str, error: str) -> None:
        if not chunk_rowids:
            return
        with acquire_db_lock(self.cfg.paths.locks_dir):
            conn = self.connect()
            try:
                conn.execute("BEGIN")
                for rid in chunk_rowids:
                    conn.execute(
                        """
                        UPDATE pending_embed
                        SET attempts = attempts + 1, last_error = ?
                        WHERE chunk_rowid = ? AND fingerprint = ?
                        """,
                        (error[:500], rid, fingerprint),
                    )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def filter_cloud_eligible_chunks(self, chunk_rowids: Sequence[int]) -> set[int]:
        """Return the subset of chunk_rowids whose owning item is currently local_only = 0."""
        if not chunk_rowids:
            return set()
        conn = self.connect()
        try:
            placeholders = ",".join("?" for _ in chunk_rowids)
            rows = conn.execute(
                f"""
                SELECT c.rowid AS chunk_rowid
                FROM chunks c
                JOIN items i ON i.id = c.item_id
                WHERE c.rowid IN ({placeholders}) AND i.local_only = 0
                """,
                tuple(chunk_rowids),
            ).fetchall()
            return {int(r["chunk_rowid"]) for r in rows}
        finally:
            conn.close()

    def fetch_pending_chunks(
        self,
        fingerprint: str,
        *,
        limit: int = 64,
        max_attempts: int = DEFAULT_MAX_EMBED_ATTEMPTS,
        exclude_local_only: bool = False,
    ) -> list[dict[str, Any]]:
        conn = self.connect()
        try:
            privacy_clause = " AND i.local_only = 0" if exclude_local_only else ""
            rows = conn.execute(
                f"""
                SELECT p.chunk_rowid, c.item_id, c.raw_text, c.chunk_hash, p.attempts
                FROM pending_embed p
                JOIN chunks c ON c.rowid = p.chunk_rowid
                JOIN items i ON i.id = c.item_id
                WHERE p.fingerprint = ? AND p.attempts < ?{privacy_clause}
                ORDER BY p.queued_at ASC, p.chunk_rowid ASC
                LIMIT ?
                """,
                (fingerprint, max_attempts, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def record_hits(
        self,
        item_ids: Sequence[str],
        *,
        accessed_at: str | None = None,
    ) -> int:
        """Increment retrieval hit telemetry in derived SQLite cache (never mutates vault SoT)."""
        unique_ids = list(dict.fromkeys(str(i) for i in item_ids if str(i).strip()))
        if not unique_ids:
            return 0
        ts = accessed_at or utc_now_iso()
        with acquire_db_lock(self.cfg.paths.locks_dir):
            conn = self.connect()
            try:
                conn.execute("BEGIN")
                conn.executemany(
                    """
                    INSERT INTO item_usage (item_id, hit_count, last_hit_at)
                    VALUES (?, 1, ?)
                    ON CONFLICT(item_id) DO UPDATE SET
                        hit_count = item_usage.hit_count + 1,
                        last_hit_at = excluded.last_hit_at
                    """,
                    [(iid, ts) for iid in unique_ids],
                )
                conn.execute("COMMIT")
                return len(unique_ids)
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def get_usage_stats(self, item_ids: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
        """Read derived hit_count / last_hit_at telemetry for diagnostics or cold-zone archival."""
        conn = self.connect()
        try:
            if item_ids is not None:
                unique_ids = list(dict.fromkeys(str(i) for i in item_ids if str(i).strip()))
                if not unique_ids:
                    return {}
                placeholders = ",".join("?" for _ in unique_ids)
                rows = conn.execute(
                    f"SELECT item_id, hit_count, last_hit_at FROM item_usage WHERE item_id IN ({placeholders})",
                    tuple(unique_ids),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT item_id, hit_count, last_hit_at FROM item_usage"
                ).fetchall()
            return {
                str(r["item_id"]): {
                    "hit_count": int(r["hit_count"]),
                    "last_hit_at": str(r["last_hit_at"]) if r["last_hit_at"] is not None else None,
                }
                for r in rows
            }
        finally:
            conn.close()

    def get_item(self, item_id: str) -> dict[str, Any] | None:
        conn = self.connect()
        try:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                return None
            chunks = conn.execute(
                "SELECT rowid, chunk_idx, raw_text, token_est, chunk_hash FROM chunks WHERE item_id = ? ORDER BY chunk_idx",
                (item_id,),
            ).fetchall()
            result = dict(row)
            result["tags"] = json.loads(result.pop("tags_json", "[]"))
            result["local_only"] = bool(result.get("local_only", 0))
            result["pinned"] = bool(result.get("pinned", 0))
            result["chunks"] = [dict(c) for c in chunks]
            return result
        finally:
            conn.close()

    def get_items_by_ids(self, item_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not item_ids:
            return {}
        conn = self.connect()
        try:
            placeholders = ",".join("?" for _ in item_ids)
            rows = conn.execute(
                f"SELECT * FROM items WHERE id IN ({placeholders})",
                tuple(item_ids),
            ).fetchall()
            out: dict[str, dict[str, Any]] = {}
            for r in rows:
                d = dict(r)
                d["tags"] = json.loads(d.pop("tags_json", "[]"))
                d["local_only"] = bool(d.get("local_only", 0))
                d["pinned"] = bool(d.get("pinned", 0))
                out[d["id"]] = d
            return out
        finally:
            conn.close()

    def list_items_with_usage(
        self,
        *,
        layers: Sequence[str] | None = None,
        read_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Return projected item metadata joined with derived item_usage telemetry."""
        conn = self.connect_readonly() if read_only else self.connect()
        try:
            item_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(items)").fetchall()
            }
            pinned_expr = "i.pinned" if "pinned" in item_cols else "0"
            conf_expr = "i.confidence" if "confidence" in item_cols else "NULL"
            arch_expr = "i.archived_at" if "archived_at" in item_cols else "NULL"
            local_expr = "i.local_only" if "local_only" in item_cols else "0"
            scope_expr = "i.scope" if "scope" in item_cols else f"'{DEFAULT_SCOPE}'"
            vfrom_expr = "i.valid_from" if "valid_from" in item_cols else "NULL"
            vto_expr = "i.valid_to" if "valid_to" in item_cols else "NULL"
            tables = {
                str(r["name"])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            has_usage = "item_usage" in tables
            layer_clause = ""
            params: list[Any] = []
            if layers:
                ph = ",".join("?" for _ in layers)
                layer_clause = f" WHERE i.layer IN ({ph})"
                params.extend(layers)

            if has_usage:
                sql = f"""
                    SELECT i.id, i.layer, i.status, i.title, i.source_ref, i.created_at, i.updated_at,
                           {local_expr} AS local_only, {pinned_expr} AS pinned,
                           {conf_expr} AS confidence, {arch_expr} AS archived_at,
                           {scope_expr} AS scope, {vfrom_expr} AS valid_from, {vto_expr} AS valid_to,
                           COALESCE(u.hit_count, 0) AS hit_count, u.last_hit_at
                    FROM items i
                    LEFT JOIN item_usage u ON u.item_id = i.id
                    {layer_clause}
                    ORDER BY i.created_at ASC, i.id ASC
                """
            else:
                sql = f"""
                    SELECT i.id, i.layer, i.status, i.title, i.source_ref, i.created_at, i.updated_at,
                           {local_expr} AS local_only, {pinned_expr} AS pinned,
                           {conf_expr} AS confidence, {arch_expr} AS archived_at,
                           {scope_expr} AS scope, {vfrom_expr} AS valid_from, {vto_expr} AS valid_to,
                           0 AS hit_count, NULL AS last_hit_at
                    FROM items i
                    {layer_clause}
                    ORDER BY i.created_at ASC, i.id ASC
                """
            rows = conn.execute(sql, tuple(params)).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                out.append(
                    {
                        "id": str(r["id"]),
                        "layer": str(r["layer"]),
                        "status": str(r["status"]),
                        "title": str(r["title"]),
                        "source_ref": str(r["source_ref"]),
                        "created_at": str(r["created_at"]),
                        "updated_at": str(r["updated_at"]),
                        "local_only": bool(r["local_only"]),
                        "pinned": bool(r["pinned"]),
                        "confidence": float(r["confidence"]) if r["confidence"] is not None else None,
                        "archived_at": str(r["archived_at"]) if r["archived_at"] is not None else None,
                        "scope": str(r["scope"] or DEFAULT_SCOPE),
                        "valid_from": str(r["valid_from"]) if r["valid_from"] is not None else None,
                        "valid_to": str(r["valid_to"]) if r["valid_to"] is not None else None,
                        "hit_count": int(r["hit_count"]),
                        "last_hit_at": str(r["last_hit_at"]) if r["last_hit_at"] is not None else None,
                    }
                )
            return out
        finally:
            conn.close()

    def search_fts(
        self,
        query: str,
        *,
        layers: Sequence[str] | None = None,
        limit: int = 40,
        include_archived: bool = False,
        scope: str | None = None,
        strict_scope: bool = False,
        include_expired: bool = False,
        as_of: str | None = None,
    ) -> list[FtsCandidate]:
        plan = build_fts_query(query)
        if not plan.strict_lexical_expr and not plan.trigram_expr:
            return []

        status_clause = (
            "i.status != 'superseded'"
            if include_archived
            else "i.status NOT IN ('superseded', 'archived')"
        )
        filter_clause = ""
        filter_params: list[Any] = []
        if layers:
            placeholders = ",".join("?" for _ in layers)
            filter_clause += f" AND i.layer IN ({placeholders})"
            filter_params.extend(layers)
        scope_sql, scope_params = _build_scope_filter(scope, strict_scope=strict_scope)
        filter_clause += scope_sql
        filter_params.extend(scope_params)
        val_sql, val_params = _build_validity_filter(include_expired, as_of=as_of)
        filter_clause += val_sql
        filter_params.extend(val_params)

        conn = self.connect()
        try:
            seen: dict[int, FtsCandidate] = {}

            def _run_lexical(expr: str, tag: str) -> None:
                sql = f"""
                    SELECT c.rowid AS chunk_rowid, c.item_id, c.chunk_idx, c.raw_text,
                           bm25(chunks_fts) AS score
                    FROM chunks_fts
                    JOIN chunks c ON c.rowid = chunks_fts.rowid
                    JOIN items i ON i.id = c.item_id
                    WHERE chunks_fts MATCH ? AND {status_clause} {filter_clause}
                    ORDER BY score ASC
                    LIMIT ?
                """
                rows = conn.execute(sql, (expr, *filter_params, limit)).fetchall()
                for r in rows:
                    rid = int(r["chunk_rowid"])
                    if rid not in seen:
                        seen[rid] = FtsCandidate(
                            chunk_rowid=rid,
                            item_id=str(r["item_id"]),
                            chunk_idx=int(r["chunk_idx"]),
                            raw_text=str(r["raw_text"]),
                            bm25_score=float(r["score"]),
                            matched_via=tag,
                        )

            if plan.strict_lexical_expr:
                try:
                    _run_lexical(plan.strict_lexical_expr, "fts_strict")
                except sqlite3.OperationalError:
                    pass

            if len(seen) < limit and plan.broad_lexical_expr and plan.broad_lexical_expr != plan.strict_lexical_expr:
                try:
                    _run_lexical(plan.broad_lexical_expr, "fts_broad")
                except sqlite3.OperationalError:
                    pass

            if len(seen) < limit and plan.trigram_expr:
                sql_tri = f"""
                    SELECT c.rowid AS chunk_rowid, c.item_id, c.chunk_idx, c.raw_text,
                           bm25(chunks_trigram_fts) AS score
                    FROM chunks_trigram_fts
                    JOIN chunks c ON c.rowid = chunks_trigram_fts.rowid
                    JOIN items i ON i.id = c.item_id
                    WHERE chunks_trigram_fts MATCH ? AND {status_clause} {filter_clause}
                    ORDER BY score ASC
                    LIMIT ?
                """
                try:
                    rows = conn.execute(sql_tri, (plan.trigram_expr, *filter_params, limit)).fetchall()
                    for r in rows:
                        rid = int(r["chunk_rowid"])
                        if rid not in seen:
                            seen[rid] = FtsCandidate(
                                chunk_rowid=rid,
                                item_id=str(r["item_id"]),
                                chunk_idx=int(r["chunk_idx"]),
                                raw_text=str(r["raw_text"]),
                                bm25_score=float(r["score"]),
                                matched_via="fts_trigram",
                            )
                except sqlite3.OperationalError:
                    pass

            # Sort strict hits ahead of broad/trigram, then lower bm25 (more negative = better in SQLite FTS5).
            priority = {"fts_strict": 0, "fts_trigram": 1, "fts_broad": 2}
            ordered = sorted(
                seen.values(),
                key=lambda c: (priority.get(c.matched_via, 9), c.bm25_score, c.chunk_rowid),
            )
            return ordered[:limit]
        finally:
            conn.close()

    def search_vector(
        self,
        query_vec: Sequence[float],
        fp: EmbeddingFingerprint,
        role: EmbedRole,
        *,
        layers: Sequence[str] | None = None,
        limit: int = 40,
        include_archived: bool = False,
        scope: str | None = None,
        strict_scope: bool = False,
        include_expired: bool = False,
        as_of: str | None = None,
    ) -> list[VectorCandidate]:
        """Search a single fingerprint-isolated vec0 table. Never mixes tables or roles."""
        if len(query_vec) != fp.target_dim:
            raise VectorDimensionMismatchError(
                f"Query vector dim {len(query_vec)} != target_dim {fp.target_dim}"
            )
        status_clause = (
            "i.status != 'superseded'"
            if include_archived
            else "i.status NOT IN ('superseded', 'archived')"
        )
        scope_sql, scope_params = _build_scope_filter(scope, strict_scope=strict_scope)
        val_sql, val_params = _build_validity_filter(include_expired, as_of=as_of)

        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT table_name, role, target_dim FROM embed_models WHERE fingerprint = ?",
                (fp.fingerprint_id,),
            ).fetchone()
            if row is None or row["role"] != role:
                return []
            if int(row["target_dim"]) != fp.target_dim:
                raise VectorDimensionMismatchError(
                    f"Registered dim {row['target_dim']} != query dim {fp.target_dim}"
                )
            table_name = str(row["table_name"])

            total_vec_rows = int(conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])
            if total_vec_rows <= 0:
                return []

            query_blob = pack_vector(query_vec)
            # Progressively expand k when filtering by layers/scope/archived/validity so filtered
            # items never crowd out active matching nearest neighbors.
            has_filters = bool(layers or not include_archived or scope is not None or not include_expired)
            k_fetch = min(
                total_vec_rows,
                max(limit * 4, 80) if has_filters else max(limit * 2, limit),
            )
            out: list[VectorCandidate] = []
            while True:
                vec_rows = conn.execute(
                    f"SELECT chunk_rowid, distance FROM {table_name} WHERE embedding MATCH ? AND k = ? ORDER BY distance ASC",
                    (query_blob, k_fetch),
                ).fetchall()
                if not vec_rows:
                    return []

                rids = [int(r["chunk_rowid"]) for r in vec_rows]
                dist_map = {int(r["chunk_rowid"]): float(r["distance"]) for r in vec_rows}
                placeholders = ",".join("?" for _ in rids)
                extra_clause = ""
                params: list[Any] = list(rids)
                if layers:
                    lph = ",".join("?" for _ in layers)
                    extra_clause += f" AND i.layer IN ({lph})"
                    params.extend(layers)
                extra_clause += scope_sql
                params.extend(scope_params)
                extra_clause += val_sql
                params.extend(val_params)

                meta_rows = conn.execute(
                    f"""
                    SELECT c.rowid AS chunk_rowid, c.item_id, c.chunk_idx, c.raw_text
                    FROM chunks c
                    JOIN items i ON i.id = c.item_id
                    WHERE c.rowid IN ({placeholders}) AND {status_clause} {extra_clause}
                    """,
                    tuple(params),
                ).fetchall()
                meta_map = {int(r["chunk_rowid"]): r for r in meta_rows}

                out = []
                for rid in rids:
                    m = meta_map.get(rid)
                    if m is None:
                        continue
                    out.append(
                        VectorCandidate(
                            chunk_rowid=rid,
                            item_id=str(m["item_id"]),
                            chunk_idx=int(m["chunk_idx"]),
                            raw_text=str(m["raw_text"]),
                            distance=dist_map[rid],
                        )
                    )
                    if len(out) >= limit:
                        return out

                if k_fetch >= total_vec_rows or len(vec_rows) < k_fetch:
                    return out
                k_fetch = min(total_vec_rows, k_fetch * 2)
        finally:
            conn.close()

    def has_inactive_validity_items(self, as_of: str | None = None) -> bool:
        """Fast indexed check whether any expired or not-yet-valid item exists at `as_of`."""
        ref_ts = normalize_validity_timestamp(as_of) if as_of is not None else utc_now_iso()
        conn = self.connect()
        try:
            row = conn.execute(
                """
                SELECT 1 FROM items
                WHERE (valid_from IS NOT NULL AND valid_from > ?)
                   OR (valid_to IS NOT NULL AND valid_to < ?)
                LIMIT 1
                """,
                (ref_ts, ref_ts),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def count_validity_excluded_matches(
        self,
        query: str,
        *,
        query_vec: Sequence[float] | None = None,
        fp: EmbeddingFingerprint | None = None,
        role: EmbedRole | None = None,
        layers: Sequence[str] | None = None,
        scope: str | None = None,
        strict_scope: bool = False,
        include_archived: bool = False,
        as_of: str | None = None,
        limit: int = 40,
    ) -> int:
        """Count distinct lexical or vector matches hidden solely by the validity window at `as_of`."""
        plan = build_fts_query(query)
        ref_ts = normalize_validity_timestamp(as_of) if as_of is not None else utc_now_iso()
        status_clause = (
            "i.status != 'superseded'"
            if include_archived
            else "i.status NOT IN ('superseded', 'archived')"
        )
        filter_clause = (
            " AND ((i.valid_from IS NOT NULL AND i.valid_from > ?) "
            "OR (i.valid_to IS NOT NULL AND i.valid_to < ?))"
        )
        filter_params: list[Any] = [ref_ts, ref_ts]
        if layers:
            placeholders = ",".join("?" for _ in layers)
            filter_clause += f" AND i.layer IN ({placeholders})"
            filter_params.extend(layers)
        scope_sql, scope_params = _build_scope_filter(scope, strict_scope=strict_scope)
        filter_clause += scope_sql
        filter_params.extend(scope_params)

        conn = self.connect()
        try:
            matched_ids: set[str] = set()
            for expr in (plan.strict_lexical_expr, plan.broad_lexical_expr):
                if not expr:
                    continue
                try:
                    rows = conn.execute(
                        f"""
                        SELECT DISTINCT c.item_id
                        FROM chunks_fts
                        JOIN chunks c ON c.rowid = chunks_fts.rowid
                        JOIN items i ON i.id = c.item_id
                        WHERE chunks_fts MATCH ? AND {status_clause} {filter_clause}
                        LIMIT ?
                        """,
                        (expr, *filter_params, limit),
                    ).fetchall()
                    for r in rows:
                        matched_ids.add(str(r["item_id"]))
                except sqlite3.OperationalError:
                    pass
            if plan.trigram_expr:
                try:
                    rows = conn.execute(
                        f"""
                        SELECT DISTINCT c.item_id
                        FROM chunks_trigram_fts
                        JOIN chunks c ON c.rowid = chunks_trigram_fts.rowid
                        JOIN items i ON i.id = c.item_id
                        WHERE chunks_trigram_fts MATCH ? AND {status_clause} {filter_clause}
                        LIMIT ?
                        """,
                        (plan.trigram_expr, *filter_params, limit),
                    ).fetchall()
                    for r in rows:
                        matched_ids.add(str(r["item_id"]))
                except sqlite3.OperationalError:
                    pass

            if query_vec is not None and fp is not None and role is not None and len(query_vec) == fp.target_dim:
                row = conn.execute(
                    "SELECT table_name, role, target_dim FROM embed_models WHERE fingerprint = ?",
                    (fp.fingerprint_id,),
                ).fetchone()
                if row is not None and row["role"] == role and int(row["target_dim"]) == fp.target_dim:
                    table_name = str(row["table_name"])
                    total_vec_rows = int(conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])
                    if total_vec_rows > 0:
                        k_fetch = min(total_vec_rows, max(limit * 4, 80))
                        vec_rows = conn.execute(
                            f"SELECT chunk_rowid FROM {table_name} WHERE embedding MATCH ? AND k = ? ORDER BY distance ASC",
                            (pack_vector(query_vec), k_fetch),
                        ).fetchall()
                        if vec_rows:
                            rids = [int(r["chunk_rowid"]) for r in vec_rows]
                            rph = ",".join("?" for _ in rids)
                            v_meta = conn.execute(
                                f"""
                                SELECT DISTINCT c.item_id
                                FROM chunks c
                                JOIN items i ON i.id = c.item_id
                                WHERE c.rowid IN ({rph}) AND {status_clause} {filter_clause}
                                LIMIT ?
                                """,
                                (*rids, *filter_params, limit),
                            ).fetchall()
                            for r in v_meta:
                                matched_ids.add(str(r["item_id"]))
            return len(matched_ids)
        finally:
            conn.close()

    def get_vector_by_item(
        self,
        item_id: str,
        fp: EmbeddingFingerprint,
        role: EmbedRole,
    ) -> list[float] | None:
        """Fetch stored primary vector for an item (supports offline doc-to-doc similarity search)."""
        conn = self.connect()
        try:
            row = conn.execute(
                "SELECT table_name, role FROM embed_models WHERE fingerprint = ?",
                (fp.fingerprint_id,),
            ).fetchone()
            if row is None or row["role"] != role:
                return None
            table_name = str(row["table_name"])
            chunk = conn.execute(
                "SELECT rowid FROM chunks WHERE item_id = ? ORDER BY chunk_idx ASC LIMIT 1",
                (item_id,),
            ).fetchone()
            if chunk is None:
                return None
            vec_row = conn.execute(
                f"SELECT embedding FROM {table_name} WHERE chunk_rowid = ?",
                (int(chunk["rowid"]),),
            ).fetchone()
            if vec_row is None:
                return None
            return unpack_vector(bytes(vec_row["embedding"]))
        finally:
            conn.close()

    def vector_stats(self) -> tuple[dict[str, int], dict[str, float], int, int]:
        """Return (pending_by_role, coverage_by_role, total_items, total_chunks) for active models."""
        conn = self.connect()
        try:
            total_items = int(conn.execute("SELECT COUNT(*) FROM items").fetchone()[0])
            total_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            cloud_chunks = int(
                conn.execute(
                    "SELECT COUNT(*) FROM chunks c JOIN items i ON i.id = c.item_id WHERE i.local_only = 0"
                ).fetchone()[0]
            )
            active_models: list[tuple[str, str]] = [
                ("primary", self.cfg.primary_embed.to_fingerprint().fingerprint_id),
            ]
            if self.cfg.fallback_embed.enabled:
                active_models.append(
                    ("offline_fallback", self.cfg.fallback_embed.to_fingerprint().fingerprint_id)
                )
            pending_by_role: dict[str, int] = {}
            coverage_by_role: dict[str, float] = {}
            for role, fp_id in active_models:
                if role == "primary":
                    p_cnt = int(
                        conn.execute(
                            """
                            SELECT COUNT(*) FROM pending_embed p
                            JOIN chunks c ON c.rowid = p.chunk_rowid
                            JOIN items i ON i.id = c.item_id
                            WHERE p.fingerprint = ? AND i.local_only = 0
                            """,
                            (fp_id,),
                        ).fetchone()[0]
                    )
                    e_cnt = int(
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
                    denom = cloud_chunks
                else:
                    p_cnt = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM pending_embed WHERE fingerprint = ?",
                            (fp_id,),
                        ).fetchone()[0]
                    )
                    e_cnt = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM chunk_embeddings WHERE fingerprint = ?",
                            (fp_id,),
                        ).fetchone()[0]
                    )
                    denom = total_chunks
                pending_by_role[role] = p_cnt
                coverage_by_role[role] = round(e_cnt / denom, 4) if denom > 0 else 1.0
            return pending_by_role, coverage_by_role, total_items, total_chunks
        finally:
            conn.close()

    def project_consolidation_run(self, conn: sqlite3.Connection, run: ConsolidationRun) -> None:
        conn.execute(
            """
            INSERT INTO consolidation_runs
                (run_id, trigger_reason, model_id, items_in, items_out, review_created,
                 status, error, started_at, finished_at, git_commit_before, git_commit_after)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                items_out=excluded.items_out,
                review_created=excluded.review_created,
                status=excluded.status,
                error=excluded.error,
                finished_at=excluded.finished_at,
                git_commit_after=excluded.git_commit_after
            """,
            (
                run.run_id,
                run.trigger_reason,
                run.model_id,
                run.items_in,
                run.items_out,
                run.review_created,
                run.status,
                run.error,
                run.started_at,
                run.finished_at,
                run.git_commit_before,
                run.git_commit_after,
            ),
        )

    def project_review_entry(self, conn: sqlite3.Connection, entry: ReviewQueueEntry) -> None:
        conn.execute(
            """
            INSERT INTO review_queue
                (id, action_type, target_item_id, proposed_json, evidence_ids_json,
                 reason, status, created_at, decided_at, decided_by, decision_note)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status=excluded.status,
                decided_at=excluded.decided_at,
                decided_by=excluded.decided_by,
                decision_note=excluded.decision_note
            """,
            (
                entry.id,
                entry.action_type,
                entry.target_item_id,
                json.dumps(entry.proposed, ensure_ascii=False),
                json.dumps(entry.evidence_ids, ensure_ascii=False),
                entry.reason,
                entry.status,
                entry.created_at,
                entry.decided_at,
                entry.decided_by,
                entry.decision_note,
            ),
        )

    def list_review_queue(self, status: str | None = "pending") -> list[dict[str, Any]]:
        conn = self.connect()
        try:
            if status:
                rows = conn.execute(
                    "SELECT * FROM review_queue WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM review_queue ORDER BY created_at DESC"
                ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["proposed"] = json.loads(d.pop("proposed_json", "{}"))
                d["evidence_ids"] = json.loads(d.pop("evidence_ids_json", "[]"))
                out.append(d)
            return out
        finally:
            conn.close()

    def rebuild(self, *, preserve_vectors: bool = True) -> RebuildReport:
        """Deterministically rebuild SQLite projection from vault/ SoT.

        Uses maintenance -> vault -> db lock order and rebuilds transactionally in-place so
        concurrent MCP processes on Windows do not hit WinError 32 file-in-use errors.
        """
        report = RebuildReport()
        with (
            acquire_maintenance_lock(self.cfg.paths.locks_dir),
            acquire_vault_lock(self.cfg.paths.locks_dir),
            acquire_db_lock(self.cfg.paths.locks_dir),
        ):
            snap = load_vault_state(self.cfg)
            report.warnings.extend(snap.warnings)

            conn = self.connect()
            try:
                self._assert_supported_db_version(conn)
                conn.execute("BEGIN")
                _exec_ddl_in_tx(conn, _DDL_CORE)
                self._ensure_migrations(conn)
                conn.execute("COMMIT")

                # Snapshot existing valid vectors keyed by (chunk_hash, fingerprint) before clearing.
                reusable: dict[tuple[str, str], tuple[str, bytes]] = {}
                if preserve_vectors:
                    models = conn.execute("SELECT fingerprint, table_name FROM embed_models").fetchall()
                    for m in models:
                        fp_id = str(m["fingerprint"])
                        tname = str(m["table_name"])
                        try:
                            vrows = conn.execute(
                                f"""
                                SELECT ce.chunk_hash, v.embedding
                                FROM chunk_embeddings ce
                                JOIN {tname} v ON v.chunk_rowid = ce.chunk_rowid
                                WHERE ce.fingerprint = ?
                                """,
                                (fp_id,),
                            ).fetchall()
                            for vr in vrows:
                                reusable[(str(vr["chunk_hash"]), fp_id)] = (tname, bytes(vr["embedding"]))
                        except sqlite3.OperationalError:
                            pass

                conn.execute("BEGIN")
                # Ensure configured primary/fallback fingerprints exist.
                prim_fp = self.cfg.primary_embed.to_fingerprint()
                self.ensure_embed_model(conn, prim_fp, "primary")
                active_fps = [prim_fp.fingerprint_id]
                local_only_fps: list[str] = []
                if self.cfg.fallback_embed.enabled:
                    fb_fp = self.cfg.fallback_embed.to_fingerprint()
                    self.ensure_embed_model(conn, fb_fp, "offline_fallback")
                    active_fps.append(fb_fp.fingerprint_id)
                    local_only_fps.append(fb_fp.fingerprint_id)

                # Clear all derived projection tables cleanly in place.
                for m in conn.execute("SELECT table_name FROM embed_models").fetchall():
                    try:
                        conn.execute(f"DELETE FROM {m['table_name']}")
                    except sqlite3.OperationalError:
                        pass
                conn.execute("DELETE FROM pending_embed")
                conn.execute("DELETE FROM chunk_embeddings")
                conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('delete-all')")
                conn.execute("INSERT INTO chunks_trigram_fts(chunks_trigram_fts) VALUES('delete-all')")
                conn.execute("DELETE FROM chunks")
                conn.execute("DELETE FROM items")
                conn.execute("DELETE FROM consolidation_runs")
                conn.execute("DELETE FROM review_queue")

                # Project events (inbox + episodic)
                for ev_id in sorted(snap.events.keys()):
                    ev, ref, status = snap.events[ev_id]
                    l0 = ev.title or ev.content.splitlines()[0][:140]
                    item = MemoryItem(
                        id=ev.id,
                        layer=ev.layer,
                        source_agent=ev.source_agent,
                        source_ref=ref,
                        title=ev.title,
                        l0_summary=l0,
                        tags=ev.tags,
                        status=status,  # type: ignore[arg-type]
                        created_at=ev.created_at,
                        updated_at=ev.created_at,
                        supersedes_id=None,
                        content_hash=ev.content_hash,
                        trust_level=trust_level_for_layer(ev.layer),
                        local_only=ev.local_only,
                        pinned=ev.pinned,
                        confidence=None,
                        archived_at=snap.archived_at_by_id.get(ev.id),
                        scope=ev.scope,
                    )
                    rowids, reused = self.upsert_item_in_tx(
                        conn,
                        item,
                        ev.content,
                        queue_fingerprints=local_only_fps if ev.local_only else active_fps,
                        reusable_vectors=reusable,
                    )
                    report.items_indexed += 1
                    report.chunks_indexed += len(rowids)
                    report.vectors_reused += reused

                # Project working drafts
                for w_id in sorted(snap.working_events.keys()):
                    ev, ref = snap.working_events[w_id]
                    item = MemoryItem(
                        id=ev.id,
                        layer="working",
                        source_agent=ev.source_agent,
                        source_ref=ref,
                        title=ev.title,
                        l0_summary=ev.title or ev.content[:140],
                        tags=ev.tags,
                        status="raw",
                        created_at=ev.created_at,
                        updated_at=ev.created_at,
                        supersedes_id=None,
                        content_hash=ev.content_hash,
                        trust_level="untrusted_memory",
                        local_only=ev.local_only,
                        pinned=ev.pinned,
                        confidence=None,
                        archived_at=None,
                        scope=ev.scope,
                    )
                    rowids, reused = self.upsert_item_in_tx(
                        conn,
                        item,
                        ev.content,
                        queue_fingerprints=local_only_fps if ev.local_only else active_fps,
                        reusable_vectors=reusable,
                    )
                    report.items_indexed += 1
                    report.chunks_indexed += len(rowids)
                    report.vectors_reused += reused

                # Project semantic facts
                for f_id in sorted(snap.facts.keys()):
                    fact, ref = snap.facts[f_id]
                    item_status = (
                        "superseded"
                        if fact.status == "superseded"
                        else ("archived" if fact.status == "archived" else "consolidated")
                    )
                    body = fact.claim
                    if fact.l1_outline:
                        body = f"{fact.l0_summary}\n" + "\n".join(f"- {b}" for b in fact.l1_outline) + f"\n\n{fact.claim}"
                    item = MemoryItem(
                        id=fact.id,
                        layer="semantic",
                        source_agent="consolidator",
                        source_ref=ref,
                        title=fact.title,
                        l0_summary=fact.l0_summary,
                        tags=fact.tags,
                        status=item_status,  # type: ignore[arg-type]
                        created_at=fact.created_at,
                        updated_at=fact.updated_at,
                        supersedes_id=fact.supersedes_id,
                        content_hash=fact.content_hash,
                        trust_level="untrusted_memory",
                        local_only=fact.local_only,
                        pinned=fact.pinned,
                        confidence=fact.confidence,
                        archived_at=snap.archived_at_by_id.get(fact.id),
                        scope=fact.scope,
                        valid_from=fact.valid_from,
                        valid_to=fact.valid_to,
                    )
                    rowids, reused = self.upsert_item_in_tx(
                        conn,
                        item,
                        body,
                        queue_fingerprints=local_only_fps if fact.local_only else active_fps,
                        reusable_vectors=reusable,
                    )
                    report.items_indexed += 1
                    report.chunks_indexed += len(rowids)
                    report.vectors_reused += reused

                # Project procedural rules
                for r_id in sorted(snap.procedural_rules.keys()):
                    rule, ref = snap.procedural_rules[r_id]
                    item = MemoryItem(
                        id=rule.id,
                        layer="procedural",
                        source_agent=rule.approved_by,
                        source_ref=ref,
                        title=rule.title,
                        l0_summary=rule.title,
                        tags=rule.tags,
                        status="consolidated",
                        created_at=rule.created_at,
                        updated_at=rule.updated_at,
                        supersedes_id=None,
                        content_hash=rule.content_hash,
                        trust_level="procedural_rule",
                        local_only=rule.local_only,
                        pinned=rule.pinned,
                        confidence=None,
                        archived_at=None,
                        scope=rule.scope,
                    )
                    rowids, reused = self.upsert_item_in_tx(
                        conn,
                        item,
                        rule.content,
                        queue_fingerprints=local_only_fps if rule.local_only else active_fps,
                        reusable_vectors=reusable,
                    )
                    report.items_indexed += 1
                    report.chunks_indexed += len(rowids)
                    report.vectors_reused += reused

                for run in snap.consolidation_runs.values():
                    self.project_consolidation_run(conn, run)
                    report.runs_projected += 1

                for entry in snap.review_queue.values():
                    self.project_review_entry(conn, entry)
                    report.reviews_projected += 1

                report.pending_queued = int(
                    conn.execute("SELECT COUNT(*) FROM pending_embed").fetchone()[0]
                )
                conn.execute("COMMIT")
                return report
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def inspect_health(
        self,
        *,
        max_attempts: int = DEFAULT_MAX_EMBED_ATTEMPTS,
        sample_limit: int = 5,
    ) -> dict[str, Any]:
        """Run strict read-only SQLite integrity, dead-letter, local_only isolation, and file-size diagnostics."""
        return inspect_store_health(self, max_attempts=max_attempts, sample_limit=sample_limit)

    def gc_vectors(
        self,
        *,
        dry_run: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """List and safely garbage-collect unreferenced orphan vec_* tables and embed_models rows."""
        return gc_orphan_vectors(self, dry_run=dry_run, force=force)

    def requeue_dead_letters(
        self,
        *,
        role: str = "all",
        max_attempts: int = DEFAULT_MAX_EMBED_ATTEMPTS,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Reset dead-lettered pending_embed rows (attempts >= max_attempts) back to active queue."""
        return _requeue_dead_letters(
            self,
            role=role,
            max_attempts=max_attempts,
            dry_run=dry_run,
        )

    def inspect_storage(self) -> dict[str, Any]:
        """Read-only inspection of SQLite file sizes, WAL bytes, freelist ratio, and disk headroom."""
        return inspect_sqlite_storage(self)

    def compact_storage(
        self,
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
        """Run threshold-gated SQLite WAL checkpoint (TRUNCATE) and optional disk-safe VACUUM."""
        return compact_sqlite_storage(
            self,
            run_wal_checkpoint=run_wal_checkpoint,
            run_vacuum=run_vacuum,
            wal_min_bytes=wal_min_bytes,
            vacuum_min_freelist_ratio=vacuum_min_freelist_ratio,
            vacuum_min_reclaimable_bytes=vacuum_min_reclaimable_bytes,
            vacuum_min_free_disk_ratio=vacuum_min_free_disk_ratio,
            vacuum_min_free_disk_bytes=vacuum_min_free_disk_bytes,
            dry_run=dry_run,
            force=force,
            busy_timeout_ms=busy_timeout_ms,
            lock_timeout_s=lock_timeout_s,
        )
