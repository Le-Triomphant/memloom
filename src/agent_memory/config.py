"""Configuration loading and path layout for memloom."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent_memory.schema import CHUNK_VERSION, EmbeddingFingerprint

DEFAULT_ROOT = Path.home() / ".memloom"


@dataclass(frozen=True)
class PathsConfig:
    root_dir: Path
    vault_dir: Path
    inbox_dir: Path
    episodic_dir: Path
    semantic_dir: Path
    topics_dir: Path
    procedural_dir: Path
    working_dir: Path
    system_dir: Path
    cache_dir: Path
    db_path: Path
    locks_dir: Path
    models_dir: Path
    logs_dir: Path


@dataclass(frozen=True)
class PrimaryEmbedConfig:
    provider: str = "openai-compatible"
    api_base: str = "https://api.openai.com/v1"
    api_key_env: str = "MEMORY_API_KEY"
    model_id: str = "text-embedding-3-small"
    weight_rev: str = "default"
    instruction_ver: str = "v1"
    target_dim: int = 1536
    supports_mrl: bool = True
    batch_size: int = 16
    timeout_s: float = 30.0
    max_retries: int = 3

    def get_api_key(self) -> str:
        return os.environ.get(self.api_key_env, "").strip()

    def to_fingerprint(self) -> EmbeddingFingerprint:
        return EmbeddingFingerprint(
            model_id=self.model_id,
            provider=self.provider,
            weight_rev=self.weight_rev,
            dtype_or_quant="cloud_fp32",
            instruction_ver=self.instruction_ver,
            target_dim=self.target_dim,
            supports_mrl=self.supports_mrl,
            normalized=True,
            chunk_ver=CHUNK_VERSION,
        )


@dataclass(frozen=True)
class FallbackEmbedConfig:
    enabled: bool = True
    provider: str = "CPUExecutionProvider"
    model_id: str = "BAAI/bge-small-zh-v1.5"
    model_dir: str = "bge-small-zh-v1.5"
    weight_rev: str = "default"
    dtype_or_quant: str = "onnx_fp32"
    instruction_ver: str = "v1"
    target_dim: int = 512
    supports_mrl: bool = False
    batch_size: int = 32

    def to_fingerprint(self) -> EmbeddingFingerprint:
        return EmbeddingFingerprint(
            model_id=self.model_id,
            provider=self.provider,
            weight_rev=self.weight_rev,
            dtype_or_quant=self.dtype_or_quant,
            instruction_ver=self.instruction_ver,
            target_dim=self.target_dim,
            supports_mrl=self.supports_mrl,
            normalized=True,
            chunk_ver=CHUNK_VERSION,
        )


@dataclass(frozen=True)
class ConsolidateConfig:
    api_base: str = "https://api.openai.com/v1"
    api_key_env: str = "MEMORY_CONSOLIDATE_API_KEY"
    model_id: str = "gpt-4o-mini"
    timeout_s: float = 180.0
    max_retries: int = 1
    batch_limit: int = 8
    min_batch_limit: int = 1
    adaptive_batch_shrink: bool = True
    batch_shrink_factor: float = 0.5
    min_confidence_auto: float = 0.75

    def get_api_key(self) -> str:
        return os.environ.get(self.api_key_env, "").strip()


@dataclass(frozen=True)
class TriggerConfig:
    backlog_threshold: int = 20
    max_age_hours: float = 24.0
    idle_ac_minutes: float = 10.0
    tick_timeout_s: float = 180.0
    fallback_bulk_ac_only_threshold: int = 30
    retry_backoff_base_minutes: float = 30.0
    retry_backoff_max_minutes: float = 360.0
    max_consecutive_failures: int = 4
    circuit_half_open_after_minutes: float = 0.0


@dataclass(frozen=True)
class RetrievalConfig:
    default_top_k: int = 8
    default_token_budget: int = 2000
    rrf_k: int = 60
    max_chunks_per_item: int = 2
    candidate_limit: int = 40
    chunk_max_chars: int = 800
    chunk_overlap_chars: int = 120
    scope_boost: float = 1.25
    expired_penalty: float = 0.70


@dataclass(frozen=True)
class ArchivalConfig:
    min_age_days: float = 60.0
    max_hit_count: int = 0
    max_confidence: float = 0.80
    include_raw_episodic: bool = True
    auto_in_tick: bool = True


@dataclass(frozen=True)
class MaintenanceConfig:
    enabled: bool = True
    check_interval_days: float = 7.0
    vacuum_interval_days: float = 30.0
    git_gc_loose_objects_threshold: int = 300
    git_gc_loose_size_kib_threshold: int = 16384
    wal_checkpoint_min_mb: float = 8.0
    vacuum_min_freelist_ratio: float = 0.20
    vacuum_min_reclaimable_mb: float = 8.0
    vacuum_min_free_disk_ratio: float = 2.5
    vacuum_min_free_disk_mb: float = 128.0
    vacuum_require_ac: bool = True
    git_gc_skip_on_battery: bool = True
    busy_timeout_ms: int = 5000
    git_gc_timeout_s: int = 120


@dataclass(frozen=True)
class VaultGitConfig:
    auto_commit: bool = True
    author_name: str = "memloom"
    author_email: str = "memloom@local"


@dataclass(frozen=True)
class AppConfig:
    paths: PathsConfig
    primary_embed: PrimaryEmbedConfig = field(default_factory=PrimaryEmbedConfig)
    fallback_embed: FallbackEmbedConfig = field(default_factory=FallbackEmbedConfig)
    consolidator: ConsolidateConfig = field(default_factory=ConsolidateConfig)
    triggers: TriggerConfig = field(default_factory=TriggerConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    archival: ArchivalConfig = field(default_factory=ArchivalConfig)
    maintenance: MaintenanceConfig = field(default_factory=MaintenanceConfig)
    vault_git: VaultGitConfig = field(default_factory=VaultGitConfig)


def _resolve_dir(root: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (root / p)


def resolve_root_dir(root_dir: str | Path | None = None) -> Path:
    if root_dir is not None:
        return Path(root_dir).resolve()
    env_home = (
        os.environ.get("MEMLOOM_HOME", "").strip()
        or os.environ.get("AGENT_MEMORY_HOME", "").strip()
    )
    if env_home:
        return Path(env_home).resolve()
    return DEFAULT_ROOT


def load_config(
    root_dir: str | Path | None = None,
    *,
    load_dotenv_file: bool = True,
) -> AppConfig:
    """Load config.toml + optional .env overrides into an immutable AppConfig."""
    root = resolve_root_dir(root_dir)
    if load_dotenv_file:
        env_file = root / ".env"
        if env_file.is_file():
            load_dotenv(env_file, override=False)

    toml_path = root / "config.toml"
    raw: dict[str, Any] = {}
    if toml_path.is_file():
        with toml_path.open("rb") as fh:
            raw = tomllib.load(fh)

    paths_raw = raw.get("paths", {})
    vault_dir = _resolve_dir(root, paths_raw.get("vault_dir", "vault"))
    cache_dir = _resolve_dir(root, paths_raw.get("cache_dir", "cache"))
    models_dir = _resolve_dir(root, paths_raw.get("models_dir", "models"))
    logs_dir = _resolve_dir(root, paths_raw.get("logs_dir", "logs"))

    paths = PathsConfig(
        root_dir=root,
        vault_dir=vault_dir,
        inbox_dir=vault_dir / "inbox",
        episodic_dir=vault_dir / "episodic",
        semantic_dir=vault_dir / "semantic",
        topics_dir=vault_dir / "topics",
        procedural_dir=vault_dir / "procedural",
        working_dir=vault_dir / "working",
        system_dir=vault_dir / "system",
        cache_dir=cache_dir,
        db_path=cache_dir / "memory.db",
        locks_dir=cache_dir / "locks",
        models_dir=models_dir,
        logs_dir=logs_dir,
    )

    emb_raw = raw.get("embedder", {})
    prim_raw = dict(emb_raw.get("primary", {}))
    if os.environ.get("MEMORY_API_BASE"):
        prim_raw["api_base"] = os.environ["MEMORY_API_BASE"].strip()
    if os.environ.get("MEMORY_EMBED_MODEL"):
        prim_raw["model_id"] = os.environ["MEMORY_EMBED_MODEL"].strip()
    if os.environ.get("MEMORY_EMBED_DIM"):
        prim_raw["target_dim"] = int(os.environ["MEMORY_EMBED_DIM"].strip())
    primary_embed = PrimaryEmbedConfig(**prim_raw)

    fb_raw = dict(emb_raw.get("offline_fallback", {}))
    # Hard safety invariant: never allow GPU / AUTO providers for local fallback.
    if fb_raw.get("provider", "CPUExecutionProvider") != "CPUExecutionProvider":
        raise ValueError(
            "offline_fallback provider must be locked to 'CPUExecutionProvider' to prevent GPU wake."
        )
    fallback_embed = FallbackEmbedConfig(**fb_raw)

    cons_raw = dict(raw.get("consolidator", {}))
    if os.environ.get("MEMORY_CONSOLIDATE_API_BASE"):
        cons_raw["api_base"] = os.environ["MEMORY_CONSOLIDATE_API_BASE"].strip()
    if os.environ.get("MEMORY_CONSOLIDATE_MODEL"):
        cons_raw["model_id"] = os.environ["MEMORY_CONSOLIDATE_MODEL"].strip()
    consolidator = ConsolidateConfig(**cons_raw)
    if consolidator.timeout_s <= 0:
        raise ValueError("consolidator.timeout_s must be > 0")
    if consolidator.max_retries < 0:
        raise ValueError("consolidator.max_retries must be >= 0")
    if consolidator.batch_limit < 1:
        raise ValueError("consolidator.batch_limit must be >= 1")
    if consolidator.min_batch_limit < 1 or consolidator.min_batch_limit > consolidator.batch_limit:
        raise ValueError("consolidator.min_batch_limit must be in [1, consolidator.batch_limit]")
    if not (0.0 < consolidator.batch_shrink_factor < 1.0):
        raise ValueError("consolidator.batch_shrink_factor must be in (0.0, 1.0)")

    triggers = TriggerConfig(**raw.get("triggers", {}))
    if triggers.circuit_half_open_after_minutes < 0:
        raise ValueError("triggers.circuit_half_open_after_minutes must be >= 0")
    retrieval = RetrievalConfig(**raw.get("retrieval", {}))
    if retrieval.scope_boost < 1.0:
        raise ValueError("retrieval.scope_boost must be >= 1.0")
    if not (0.0 < retrieval.expired_penalty <= 1.0):
        raise ValueError("retrieval.expired_penalty must be in (0.0, 1.0]")
    archival = ArchivalConfig(**raw.get("archival", {}))
    if archival.min_age_days < 0:
        raise ValueError("archival.min_age_days must be >= 0")
    if archival.max_hit_count < 0:
        raise ValueError("archival.max_hit_count must be >= 0")
    if not (0.0 <= archival.max_confidence <= 1.0):
        raise ValueError("archival.max_confidence must be in [0.0, 1.0]")

    maintenance = MaintenanceConfig(**raw.get("maintenance", {}))
    if maintenance.check_interval_days < 0:
        raise ValueError("maintenance.check_interval_days must be >= 0")
    if maintenance.vacuum_interval_days < 0:
        raise ValueError("maintenance.vacuum_interval_days must be >= 0")
    if maintenance.git_gc_loose_objects_threshold < 0:
        raise ValueError("maintenance.git_gc_loose_objects_threshold must be >= 0")
    if maintenance.git_gc_loose_size_kib_threshold < 0:
        raise ValueError("maintenance.git_gc_loose_size_kib_threshold must be >= 0")
    if maintenance.wal_checkpoint_min_mb < 0:
        raise ValueError("maintenance.wal_checkpoint_min_mb must be >= 0")
    if not (0.0 <= maintenance.vacuum_min_freelist_ratio <= 1.0):
        raise ValueError("maintenance.vacuum_min_freelist_ratio must be in [0.0, 1.0]")
    if maintenance.vacuum_min_reclaimable_mb < 0:
        raise ValueError("maintenance.vacuum_min_reclaimable_mb must be >= 0")
    if maintenance.vacuum_min_free_disk_ratio < 1.0:
        raise ValueError("maintenance.vacuum_min_free_disk_ratio must be >= 1.0")
    if maintenance.vacuum_min_free_disk_mb < 0:
        raise ValueError("maintenance.vacuum_min_free_disk_mb must be >= 0")
    if maintenance.busy_timeout_ms < 100:
        raise ValueError("maintenance.busy_timeout_ms must be >= 100")
    if maintenance.git_gc_timeout_s < 10:
        raise ValueError("maintenance.git_gc_timeout_s must be >= 10")

    vault_git = VaultGitConfig(**raw.get("vault_git", {}))

    return AppConfig(
        paths=paths,
        primary_embed=primary_embed,
        fallback_embed=fallback_embed,
        consolidator=consolidator,
        triggers=triggers,
        retrieval=retrieval,
        archival=archival,
        maintenance=maintenance,
        vault_git=vault_git,
    )


def ensure_directories(cfg: AppConfig) -> None:
    """Create all vault, cache, lock, model, and log directories."""
    p = cfg.paths
    for directory in (
        p.root_dir,
        p.vault_dir,
        p.inbox_dir,
        p.episodic_dir,
        p.semantic_dir,
        p.topics_dir,
        p.procedural_dir,
        p.working_dir,
        p.system_dir,
        p.cache_dir,
        p.locks_dir,
        p.models_dir,
        p.logs_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
