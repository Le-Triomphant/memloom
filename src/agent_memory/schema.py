"""Frozen shared data models, IDs, hashing, and fingerprint contracts."""

from __future__ import annotations

import hashlib
import re
import secrets
import unicodedata
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION = 3
CHUNK_VERSION = "v1"
DEFAULT_SCOPE = "global"

_SCOPE_ALLOWED_RE = re.compile(r"^[\w\u4e00-\u9fff./:-]{1,128}$", re.UNICODE)
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

Layer = Literal["working", "episodic", "semantic", "procedural"]
ItemStatus = Literal["raw", "consolidated", "superseded", "archived"]
LifecycleAction = Literal["pin", "unpin", "archive", "unarchive"]
EmbedRole = Literal["primary", "offline_fallback", "archive"]
TrustLevel = Literal["untrusted_memory", "procedural_rule"]
TriggerReason = Literal["idle_ac", "backlog", "max_age", "manual"]
RunStatus = Literal["running", "succeeded", "failed"]
ReviewActionType = Literal[
    "update_procedural",
    "delete_episodic",
    "conflict_resolution",
    "merge_candidate",
]
ReviewStatus = Literal["pending", "approved", "rejected"]
SearchModeUsed = Literal["hybrid_primary", "hybrid_offline_fallback", "fts_fallback"]


def utc_now_iso() -> str:
    """Return canonical UTC ISO-8601 timestamp with trailing Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_utc_iso(ts: str) -> datetime:
    """Parse canonical UTC ISO-8601 timestamp into timezone-aware datetime."""
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize_scope(value: Any) -> str:
    """Validate and normalize a memory scope identifier (defaults to 'global')."""
    if value is None:
        return DEFAULT_SCOPE
    if not isinstance(value, str):
        raise ValueError(f"Invalid scope type: {type(value).__name__}")
    cleaned = value.strip().lower()
    if not cleaned:
        return DEFAULT_SCOPE
    if ".." in cleaned or cleaned.startswith("/") or cleaned.endswith("/") or "//" in cleaned:
        raise ValueError(f"Invalid scope value {value!r}: path traversal or empty segments forbidden")
    if not _SCOPE_ALLOWED_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid scope value {value!r}: expected 1..128 chars of letters/digits/CJK/._:/-"
        )
    return cleaned


def normalize_validity_timestamp(value: Any, *, end_of_day: bool = False) -> str | None:
    """Normalize an optional ISO-8601 date or timestamp into canonical UTC ISO-8601.

    Canonical fixed-width UTC strings guarantee that SQLite lexical comparisons match chronological order.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Invalid validity timestamp type: {type(value).__name__}")
    cleaned = value.strip()
    if not cleaned:
        return None
    if _DATE_ONLY_RE.fullmatch(cleaned):
        dt = datetime.strptime(cleaned, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if end_of_day:
            dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    dt = parse_utc_iso(cleaned)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def make_id(prefix: str) -> str:
    """Create a sortable, collision-resistant ASCII identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}_{secrets.token_hex(6)}"


def normalize_text(text: str) -> str:
    """Normalize text for deterministic hashing (NFC + LF line endings)."""
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def compute_content_hash(text: str) -> str:
    """Compute SHA-256 hex digest over normalized text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def trust_level_for_layer(layer: Layer) -> TrustLevel:
    """Map memory layer to retrieval trust level."""
    return "procedural_rule" if layer == "procedural" else "untrusted_memory"


class MemoryEvent(BaseModel):
    """Append-only raw event record stored in vault/inbox/*.jsonl or vault/episodic/*.jsonl."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: make_id("evt"))
    schema_version: int = SCHEMA_VERSION
    layer: Layer = "episodic"
    source_agent: str = Field(min_length=1)
    title: str = ""
    content: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    topic_hint: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    content_hash: str = ""
    local_only: bool = False
    pinned: bool = False
    scope: str = DEFAULT_SCOPE
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("scope", mode="before")
    @classmethod
    def _validate_scope(cls, value: Any) -> str:
        return normalize_scope(value)

    @field_validator("tags", mode="before")
    @classmethod
    def _clean_tags(cls, value: Any) -> list[str]:
        if value is None:
            return []
        seen: set[str] = set()
        out: list[str] = []
        for raw in value:
            tag = str(raw).strip()
            if tag and tag not in seen:
                seen.add(tag)
                out.append(tag)
        return out

    def model_post_init(self, __context: Any) -> None:
        if not self.content_hash:
            self.content_hash = compute_content_hash(self.content)


class SettlementRecord(BaseModel):
    """Append-only settlement marker recording that an inbox event was archived/consolidated."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: make_id("set"))
    schema_version: int = SCHEMA_VERSION
    run_id: str
    event_id: str
    episodic_ref: str
    settled_at: str = Field(default_factory=utc_now_iso)


class SemanticFact(BaseModel):
    """Canonical semantic memory record stored in vault/semantic/facts.jsonl."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: make_id("fct"))
    schema_version: int = SCHEMA_VERSION
    topic_slug: str = Field(min_length=1)
    title: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    l0_summary: str = Field(min_length=1)
    l1_outline: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0, default=0.85)
    status: Literal["active", "superseded", "conflicted", "archived"] = "active"
    supersedes_id: str | None = None
    conflict_with_ids: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    content_hash: str = ""
    local_only: bool = False
    pinned: bool = False
    scope: str = DEFAULT_SCOPE
    valid_from: str | None = None
    valid_to: str | None = None

    @field_validator("scope", mode="before")
    @classmethod
    def _validate_scope(cls, value: Any) -> str:
        return normalize_scope(value)

    @field_validator("valid_from", mode="before")
    @classmethod
    def _validate_valid_from(cls, value: Any) -> str | None:
        return normalize_validity_timestamp(value, end_of_day=False)

    @field_validator("valid_to", mode="before")
    @classmethod
    def _validate_valid_to(cls, value: Any) -> str | None:
        return normalize_validity_timestamp(value, end_of_day=True)

    def model_post_init(self, __context: Any) -> None:
        if self.valid_from is not None and self.valid_to is not None and self.valid_from > self.valid_to:
            raise ValueError(
                f"valid_from ({self.valid_from}) must be <= valid_to ({self.valid_to})"
            )
        if not self.content_hash:
            self.content_hash = compute_content_hash(f"{self.title}\n{self.claim}")


class ProceduralRule(BaseModel):
    """Protected stable rule/preference stored in vault/procedural/<slug>.md."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: make_id("prc"))
    schema_version: int = SCHEMA_VERSION
    slug: str = Field(min_length=1)
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    approved_by: str = "user"
    approved_review_id: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    content_hash: str = ""
    local_only: bool = False
    pinned: bool = False
    scope: str = DEFAULT_SCOPE

    @field_validator("scope", mode="before")
    @classmethod
    def _validate_scope(cls, value: Any) -> str:
        return normalize_scope(value)

    def model_post_init(self, __context: Any) -> None:
        if not self.content_hash:
            self.content_hash = compute_content_hash(f"{self.title}\n{self.content}")


class LifecycleEvent(BaseModel):
    """Append-only lifecycle state transition persisted in vault/system/lifecycle.jsonl."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: make_id("lfc"))
    schema_version: int = SCHEMA_VERSION
    item_id: str = Field(min_length=1)
    action: LifecycleAction
    reason: str = ""
    actor: str = "system"
    created_at: str = Field(default_factory=utc_now_iso)


class MemoryItem(BaseModel):
    """Projected item row stored in cache/memory.db `items` table."""

    model_config = ConfigDict(extra="forbid")

    id: str
    layer: Layer
    source_agent: str
    source_ref: str
    title: str = ""
    l0_summary: str = ""
    tags: list[str] = Field(default_factory=list)
    status: ItemStatus = "raw"
    created_at: str
    updated_at: str
    supersedes_id: str | None = None
    content_hash: str
    trust_level: TrustLevel = "untrusted_memory"
    local_only: bool = False
    pinned: bool = False
    confidence: float | None = None
    archived_at: str | None = None
    scope: str = DEFAULT_SCOPE
    valid_from: str | None = None
    valid_to: str | None = None

    @field_validator("scope", mode="before")
    @classmethod
    def _validate_scope(cls, value: Any) -> str:
        return normalize_scope(value)

    @field_validator("valid_from", mode="before")
    @classmethod
    def _validate_valid_from(cls, value: Any) -> str | None:
        return normalize_validity_timestamp(value, end_of_day=False)

    @field_validator("valid_to", mode="before")
    @classmethod
    def _validate_valid_to(cls, value: Any) -> str | None:
        return normalize_validity_timestamp(value, end_of_day=True)

    def model_post_init(self, __context: Any) -> None:
        if self.valid_from is not None and self.valid_to is not None and self.valid_from > self.valid_to:
            raise ValueError(
                f"valid_from ({self.valid_from}) must be <= valid_to ({self.valid_to})"
            )


class ChunkRecord(BaseModel):
    """Projected text chunk row shared by FTS5 and sqlite-vec tables."""

    model_config = ConfigDict(extra="forbid")

    rowid: int | None = None
    item_id: str
    chunk_idx: int = Field(ge=0)
    raw_text: str
    segmented_text: str
    token_est: int = Field(ge=1)
    chunk_hash: str
    created_at: str = Field(default_factory=utc_now_iso)


class EmbeddingFingerprint(BaseModel):
    """Immutable vector-space identity; only matching fingerprints share a vec0 table."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    weight_rev: str = "default"
    dtype_or_quant: str = "fp32"
    instruction_ver: str = "v1"
    target_dim: int = Field(gt=0)
    supports_mrl: bool = False
    normalized: bool = True
    chunk_ver: str = CHUNK_VERSION

    @property
    def fingerprint_id(self) -> str:
        return (
            f"{self.provider}|{self.model_id}|{self.weight_rev}|{self.dtype_or_quant}|"
            f"{self.instruction_ver}|dim={self.target_dim}|mrl={int(self.supports_mrl)}|"
            f"norm={int(self.normalized)}|chunk={self.chunk_ver}"
        )

    @property
    def short_hash(self) -> str:
        return hashlib.sha256(self.fingerprint_id.encode("utf-8")).hexdigest()[:12]

    def table_name(self, role: EmbedRole) -> str:
        prefix = {"primary": "vec_p_", "offline_fallback": "vec_f_", "archive": "vec_a_"}[role]
        return f"{prefix}{self.short_hash}"


class ConsolidationRun(BaseModel):
    """Durable consolidation journal entry persisted in vault/system/consolidation_runs.jsonl."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(default_factory=lambda: make_id("run"))
    schema_version: int = SCHEMA_VERSION
    trigger_reason: TriggerReason
    model_id: str
    input_event_ids: list[str] = Field(default_factory=list)
    items_in: int = Field(ge=0)
    items_out: int = Field(ge=0, default=0)
    review_created: int = Field(ge=0, default=0)
    status: RunStatus = "running"
    error: str | None = None
    started_at: str = Field(default_factory=utc_now_iso)
    finished_at: str | None = None
    git_commit_before: str | None = None
    git_commit_after: str | None = None


class ReviewQueueEntry(BaseModel):
    """Durable review queue entry persisted in vault/system/review_queue.jsonl."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: make_id("rev"))
    schema_version: int = SCHEMA_VERSION
    action_type: ReviewActionType
    target_item_id: str | None = None
    proposed: dict[str, Any] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=1)
    status: ReviewStatus = "pending"
    created_at: str = Field(default_factory=utc_now_iso)
    decided_at: str | None = None
    decided_by: str | None = None
    decision_note: str | None = None


class SearchHit(BaseModel):
    """Single item-level search result returned by retriever and MCP."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    layer: Layer
    trust_level: TrustLevel
    title: str
    l0_summary: str
    snippet: str
    source_ref: str
    tags: list[str] = Field(default_factory=list)
    score: float
    lexical_rank: int | None = None
    vector_rank: int | None = None
    created_at: str
    updated_at: str
    supersedes_id: str | None = None
    local_only: bool = False
    status: ItemStatus = "consolidated"
    pinned: bool = False
    scope: str = DEFAULT_SCOPE
    valid_from: str | None = None
    valid_to: str | None = None


class SearchResponse(BaseModel):
    """Structured search response with routing metadata and budget telemetry."""

    model_config = ConfigDict(extra="forbid")

    query: str
    mode_used: SearchModeUsed
    hits: list[SearchHit] = Field(default_factory=list)
    total_candidates: int = 0
    token_budget: int = 2000
    token_used_est: int = 0
    warnings: list[str] = Field(default_factory=list)


class StatusSnapshot(BaseModel):
    """Health and coverage snapshot returned by CLI and MCP `memory_status`."""

    model_config = ConfigDict(extra="forbid")

    vault_dir: str
    db_path: str
    inbox_pending_count: int = 0
    oldest_pending_age_hours: float | None = None
    total_items: int = 0
    total_chunks: int = 0
    pending_embed_by_role: dict[str, int] = Field(default_factory=dict)
    vector_coverage_by_role: dict[str, float] = Field(default_factory=dict)
    primary_fingerprint: str | None = None
    fallback_fingerprint: str | None = None
    power_on_ac: bool | None = None
    idle_seconds: float | None = None
    last_consolidation_at: str | None = None
    review_pending_count: int = 0
    local_only_count: int = 0
    warnings: list[str] = Field(default_factory=list)
