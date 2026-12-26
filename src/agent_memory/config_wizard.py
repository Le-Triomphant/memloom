"""Pure configuration wizard logic for memloom (CLI & future Web UI shared L2 module).

This module deliberately contains no terminal I/O (`input`, `getpass`, `print`) and
no UI framework bindings. It provides:
- Curated OpenAI-compatible provider presets for primary embeddings and sleep consolidation;
- Masked configuration summaries that never expose plaintext secrets;
- Strict input validation (URLs, env var names, numeric ranges, newline-injection guards);
- Lossless atomic updates for `config.toml` and `.env` with `dry_run` preview support;
- Optional endpoint connectivity probes with injectable client factories for offline testing.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import tempfile
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence
from urllib.parse import urlsplit

from dotenv import dotenv_values
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from agent_memory.config import (
    ConsolidateConfig,
    FallbackEmbedConfig,
    PrimaryEmbedConfig,
    resolve_root_dir,
)
from agent_memory.security import scan_and_guard

_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_SECTION_HEADER_RE = re.compile(r"^\s*\[([^\[\]]+)\]\s*(?:#.*)?$")
_ENV_ASSIGN_RE = re.compile(r"^(\s*(?:export\s+)?)([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_LOCALHOST_HOSTS = {"localhost", "127.0.0.1", "::1"}

SecretActionKind = Literal["keep", "set", "clear"]
SecretSource = Literal["env", "dotenv", "none"]
ClientFactory = Callable[[str, str, float], Any]


class ConfigValidationError(ValueError):
    """Raised when configuration inputs fail validation."""

    def __init__(self, errors: Sequence[str] | str) -> None:
        if isinstance(errors, str):
            self.errors = [errors]
        else:
            self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass(frozen=True)
class EmbeddingPreset:
    id: str
    label: str
    provider: str
    api_base: str
    model_id: str
    target_dim: int
    supports_mrl: bool
    api_key_env: str = "MEMORY_API_KEY"
    requires_api_key: bool = True
    default_batch_size: int = 16
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConsolidatorPreset:
    id: str
    label: str
    api_base: str
    model_id: str
    api_key_env: str = "MEMORY_CONSOLIDATE_API_KEY"
    requires_api_key: bool = True
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EMBEDDING_PRESETS: dict[str, EmbeddingPreset] = {
    "openai": EmbeddingPreset(
        id="openai",
        label="OpenAI",
        provider="openai-compatible",
        api_base="https://api.openai.com/v1",
        model_id="text-embedding-3-small",
        target_dim=1536,
        supports_mrl=True,
        api_key_env="MEMORY_API_KEY",
        requires_api_key=True,
        default_batch_size=16,
        notes="Official OpenAI embeddings endpoint (supports Matryoshka dimension reduction).",
    ),
    "dashscope": EmbeddingPreset(
        id="dashscope",
        label="Alibaba Cloud Bailian (DashScope)",
        provider="dashscope",
        api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model_id="text-embedding-v3",
        target_dim=1024,
        supports_mrl=True,
        api_key_env="MEMORY_API_KEY",
        requires_api_key=True,
        default_batch_size=10,
        notes="DashScope OpenAI-compatible mode (automatically clamps batch size <= 10).",
    ),
    "siliconflow": EmbeddingPreset(
        id="siliconflow",
        label="SiliconFlow",
        provider="openai-compatible",
        api_base="https://api.siliconflow.cn/v1",
        model_id="BAAI/bge-m3",
        target_dim=1024,
        supports_mrl=False,
        api_key_env="MEMORY_API_KEY",
        requires_api_key=True,
        default_batch_size=16,
        notes="SiliconFlow hosted open-weight embedding models.",
    ),
    "ollama": EmbeddingPreset(
        id="ollama",
        label="Ollama (Local)",
        provider="openai-compatible",
        api_base="http://localhost:11434/v1",
        model_id="nomic-embed-text",
        target_dim=768,
        supports_mrl=False,
        api_key_env="MEMORY_API_KEY",
        requires_api_key=False,
        default_batch_size=16,
        notes="Local Ollama OpenAI-compatible server; API key is optional.",
    ),
    "custom": EmbeddingPreset(
        id="custom",
        label="Custom OpenAI-compatible endpoint",
        provider="openai-compatible",
        api_base="",
        model_id="",
        target_dim=1536,
        supports_mrl=False,
        api_key_env="MEMORY_API_KEY",
        requires_api_key=True,
        default_batch_size=16,
        notes="Specify any OpenAI-compatible /v1/embeddings endpoint.",
    ),
}

CONSOLIDATOR_PRESETS: dict[str, ConsolidatorPreset] = {
    "openai": ConsolidatorPreset(
        id="openai",
        label="OpenAI",
        api_base="https://api.openai.com/v1",
        model_id="gpt-4o-mini",
        api_key_env="MEMORY_CONSOLIDATE_API_KEY",
        requires_api_key=True,
        notes="OpenAI chat completions endpoint.",
    ),
    "deepseek": ConsolidatorPreset(
        id="deepseek",
        label="DeepSeek",
        api_base="https://api.deepseek.com/v1",
        model_id="deepseek-chat",
        api_key_env="MEMORY_CONSOLIDATE_API_KEY",
        requires_api_key=True,
        notes="DeepSeek OpenAI-compatible chat endpoint.",
    ),
    "dashscope": ConsolidatorPreset(
        id="dashscope",
        label="Alibaba Cloud Bailian (DashScope)",
        api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model_id="qwen-plus",
        api_key_env="MEMORY_CONSOLIDATE_API_KEY",
        requires_api_key=True,
        notes="Alibaba Cloud Bailian OpenAI-compatible chat endpoint.",
    ),
    "openrouter": ConsolidatorPreset(
        id="openrouter",
        label="OpenRouter",
        api_base="https://openrouter.ai/api/v1",
        model_id="openai/gpt-4o-mini",
        api_key_env="MEMORY_CONSOLIDATE_API_KEY",
        requires_api_key=True,
        notes="OpenRouter unified OpenAI-compatible gateway.",
    ),
    "ollama": ConsolidatorPreset(
        id="ollama",
        label="Ollama (Local)",
        api_base="http://localhost:11434/v1",
        model_id="qwen2.5:7b",
        api_key_env="MEMORY_CONSOLIDATE_API_KEY",
        requires_api_key=False,
        notes="Local Ollama OpenAI-compatible chat endpoint; API key is optional.",
    ),
    "custom": ConsolidatorPreset(
        id="custom",
        label="Custom OpenAI-compatible endpoint",
        api_base="",
        model_id="",
        api_key_env="MEMORY_CONSOLIDATE_API_KEY",
        requires_api_key=True,
        notes="Specify any OpenAI-compatible /v1/chat/completions endpoint.",
    ),
}


def list_presets() -> dict[str, list[dict[str, Any]]]:
    """Return serializable preset catalogs for CLI or Web UI rendering."""
    return {
        "embedding": [p.to_dict() for p in EMBEDDING_PRESETS.values()],
        "consolidator": [p.to_dict() for p in CONSOLIDATOR_PRESETS.values()],
    }


def mask_secret(value: str | None) -> str:
    """Return a non-reversible masked preview of a secret value."""
    if value is None:
        return "<not set>"
    cleaned = value.strip()
    if not cleaned:
        return "<not set>"
    if len(cleaned) >= 10:
        return f"{cleaned[:3]}***{cleaned[-4:]}"
    return "***"


def redact_secret_text(text: str, secrets: Sequence[str] = ()) -> str:
    """Scrub exact secret values and high-confidence secret patterns from free text."""
    out = text
    for secret in sorted({s.strip() for s in secrets if s and s.strip()}, key=len, reverse=True):
        out = out.replace(secret, "[REDACTED]")
    return scan_and_guard(out, mode="redact").sanitized_text


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def validate_api_base(url: str, *, field_name: str = "api_base") -> str:
    """Validate an http(s) API base URL, rejecting control chars, spaces, userinfo, query, and fragment."""
    if not isinstance(url, str):
        raise ConfigValidationError(f"{field_name} must be a string")
    if _has_control_chars(url):
        raise ConfigValidationError(f"{field_name} must not contain control characters or newlines")
    cleaned = url.strip()
    if not cleaned:
        raise ConfigValidationError(f"{field_name} must not be empty")
    if any(ch.isspace() for ch in cleaned):
        raise ConfigValidationError(f"{field_name} must not contain whitespace")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise ConfigValidationError(f"{field_name} must start with http:// or https://")
    if not parsed.netloc or not parsed.hostname:
        raise ConfigValidationError(f"{field_name} must include a valid host")
    if parsed.username is not None or parsed.password is not None:
        raise ConfigValidationError(f"{field_name} must not embed credentials in the URL")
    if parsed.query or parsed.fragment:
        raise ConfigValidationError(f"{field_name} must not contain query parameters or fragments")
    return cleaned.rstrip("/")


def validate_env_var_name(name: str, *, field_name: str = "api_key_env") -> str:
    """Validate an uppercase POSIX environment variable identifier."""
    if not isinstance(name, str) or not _ENV_NAME_RE.fullmatch(name):
        raise ConfigValidationError(
            f"{field_name} must match ^[A-Z][A-Z0-9_]*$ (got {name!r})"
        )
    return name


def validate_non_empty_text(value: str, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ConfigValidationError(f"{field_name} must be a string")
    if _has_control_chars(value):
        raise ConfigValidationError(f"{field_name} must not contain control characters or newlines")
    cleaned = value.strip()
    if not cleaned:
        raise ConfigValidationError(f"{field_name} must not be empty")
    return cleaned


def validate_positive_int(value: int, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigValidationError(f"{field_name} must be a positive integer (>= 1)")
    return value


def validate_positive_float(value: float, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigValidationError(f"{field_name} must be a positive number")
    val = float(value)
    if math.isnan(val) or math.isinf(val) or val <= 0.0:
        raise ConfigValidationError(f"{field_name} must be a finite positive number (> 0)")
    return val


def validate_secret_value(value: str, *, field_name: str = "api_key") -> str:
    """Reject newline/carriage-return/NUL characters to prevent .env line injection."""
    if not isinstance(value, str):
        raise ConfigValidationError(f"{field_name} must be a string")
    if any(ch in value for ch in ("\r", "\n", "\x00")):
        raise ConfigValidationError(
            f"{field_name} must not contain newline, carriage-return, or NUL characters"
        )
    return value


def format_dotenv_value(value: str) -> str:
    """Format a validated value safely for a .env assignment line."""
    validate_secret_value(value)
    if value == "":
        return ""
    needs_quotes = (
        value != value.strip()
        or any(ch in value for ch in (" ", "\t", "#", '"', "'", "\\", "$", "=", ";"))
    )
    if not needs_quotes:
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


@dataclass(frozen=True)
class PrimaryEmbedSummary:
    provider: str
    api_base: str
    model_id: str
    target_dim: int
    supports_mrl: bool
    batch_size: int
    timeout_s: float
    max_retries: int
    api_key_env: str
    secret_set: bool
    secret_masked: str
    secret_source: SecretSource


@dataclass(frozen=True)
class ConsolidatorSummary:
    api_base: str
    model_id: str
    timeout_s: float
    max_retries: int
    batch_limit: int
    min_confidence_auto: float
    api_key_env: str
    secret_set: bool
    secret_masked: str
    secret_source: SecretSource
    min_batch_limit: int = 1
    adaptive_batch_shrink: bool = True


@dataclass(frozen=True)
class OfflineFallbackSummary:
    enabled: bool
    provider: str
    model_id: str
    model_dir: str
    target_dim: int
    batch_size: int
    models_dir: str
    model_path_exists: bool


@dataclass(frozen=True)
class ConfigSummary:
    root_dir: str
    config_path: str
    config_exists: bool
    env_path: str
    env_exists: bool
    vault_initialized: bool
    primary_embed: PrimaryEmbedSummary
    consolidator: ConsolidatorSummary
    offline_fallback: OfflineFallbackSummary

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SecretAction:
    action: SecretActionKind = "keep"
    value: str | None = None

    def __post_init__(self) -> None:
        if self.action not in {"keep", "set", "clear"}:
            raise ConfigValidationError(f"Unsupported secret action: {self.action!r}")
        if self.action == "set":
            if self.value is None:
                raise ConfigValidationError("SecretAction(action='set') requires a string value")
            validate_secret_value(self.value)


@dataclass(frozen=True)
class PrimaryEmbedUpdate:
    provider: str | None = None
    api_base: str | None = None
    model_id: str | None = None
    target_dim: int | None = None
    supports_mrl: bool | None = None
    batch_size: int | None = None
    timeout_s: float | None = None
    api_key_env: str | None = None
    secret: SecretAction = field(default_factory=SecretAction)


@dataclass(frozen=True)
class ConsolidatorUpdate:
    api_base: str | None = None
    model_id: str | None = None
    timeout_s: float | None = None
    batch_limit: int | None = None
    min_batch_limit: int | None = None
    adaptive_batch_shrink: bool | None = None
    api_key_env: str | None = None
    secret: SecretAction = field(default_factory=SecretAction)


@dataclass(frozen=True)
class OfflineFallbackUpdate:
    enabled: bool | None = None
    model_dir: str | None = None


@dataclass(frozen=True)
class ConfigUpdateRequest:
    primary_embed: PrimaryEmbedUpdate | None = None
    consolidator: ConsolidatorUpdate | None = None
    offline_fallback: OfflineFallbackUpdate | None = None


@dataclass(frozen=True)
class ConfigFieldChange:
    section: str
    key: str
    before: Any
    after: Any


@dataclass(frozen=True)
class SecretChange:
    env_var: str
    action: SecretActionKind
    before_masked: str
    after_masked: str


@dataclass(frozen=True)
class ConfigApplyResult:
    root_dir: str
    config_path: str
    env_path: str
    dry_run: bool
    applied: bool
    config_changed: bool
    env_changed: bool
    field_changes: list[ConfigFieldChange]
    secret_changes: list[SecretChange]
    summary: ConfigSummary

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EmbedProbeResult:
    ok: bool
    api_base: str
    model_id: str
    expected_dim: int
    observed_dim: int | None
    dim_matches_config: bool | None
    latency_ms: float | None
    warning: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConsolidatorProbeResult:
    ok: bool
    api_base: str
    model_id: str
    latency_ms: float | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProbeReport:
    embed: EmbedProbeResult | None = None
    consolidator: ConsolidatorProbeResult | None = None

    @property
    def all_ok(self) -> bool:
        results = [r for r in (self.embed, self.consolidator) if r is not None]
        return bool(results) and all(r.ok for r in results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_ok": self.all_ok,
            "embed": self.embed.to_dict() if self.embed is not None else None,
            "consolidator": self.consolidator.to_dict() if self.consolidator is not None else None,
        }


def _read_toml_dict(toml_path: Path) -> tuple[dict[str, Any], str | None]:
    if not toml_path.is_file():
        return {}, None
    raw_text = toml_path.read_text(encoding="utf-8")
    return tomllib.loads(raw_text), raw_text


def _read_dotenv_dict(env_path: Path) -> tuple[dict[str, str], str | None]:
    if not env_path.is_file():
        return {}, None
    raw_text = env_path.read_text(encoding="utf-8")
    parsed = dotenv_values(stream=io.StringIO(raw_text))
    cleaned = {k: (v if v is not None else "") for k, v in parsed.items()}
    return cleaned, raw_text


def _resolve_secret(
    env_var: str,
    dotenv_map: Mapping[str, str],
    proc_env: Mapping[str, str],
) -> tuple[str, SecretSource]:
    proc_val = proc_env.get(env_var, "")
    if proc_val and proc_val.strip():
        return proc_val.strip(), "env"
    file_val = dotenv_map.get(env_var, "")
    if file_val and file_val.strip():
        return file_val.strip(), "dotenv"
    return "", "none"


def _effective_env_lookup(
    key: str,
    dotenv_map: Mapping[str, str],
    proc_env: Mapping[str, str],
) -> str:
    val = proc_env.get(key, "")
    if val and val.strip():
        return val.strip()
    return dotenv_map.get(key, "").strip()


def _build_summary_from_state(
    root: Path,
    raw_toml: Mapping[str, Any],
    dotenv_map: Mapping[str, str],
    proc_env: Mapping[str, str],
    *,
    config_exists: bool,
    env_exists: bool,
) -> ConfigSummary:
    paths_raw = raw_toml.get("paths", {})
    models_rel = str(paths_raw.get("models_dir", "models"))
    models_path = Path(models_rel)
    if not models_path.is_absolute():
        models_path = root / models_path
    vault_rel = str(paths_raw.get("vault_dir", "vault"))
    vault_path = Path(vault_rel)
    if not vault_path.is_absolute():
        vault_path = root / vault_path

    emb_raw = raw_toml.get("embedder", {})
    prim_raw = dict(emb_raw.get("primary", {}))
    env_api_base = _effective_env_lookup("MEMORY_API_BASE", dotenv_map, proc_env)
    env_embed_model = _effective_env_lookup("MEMORY_EMBED_MODEL", dotenv_map, proc_env)
    env_embed_dim = _effective_env_lookup("MEMORY_EMBED_DIM", dotenv_map, proc_env)
    if env_api_base:
        prim_raw["api_base"] = env_api_base
    if env_embed_model:
        prim_raw["model_id"] = env_embed_model
    if env_embed_dim:
        prim_raw["target_dim"] = int(env_embed_dim)
    primary = PrimaryEmbedConfig(**prim_raw)

    fb_raw = dict(emb_raw.get("offline_fallback", {}))
    fallback = FallbackEmbedConfig(**fb_raw)

    cons_raw = dict(raw_toml.get("consolidator", {}))
    env_cons_base = _effective_env_lookup("MEMORY_CONSOLIDATE_API_BASE", dotenv_map, proc_env)
    env_cons_model = _effective_env_lookup("MEMORY_CONSOLIDATE_MODEL", dotenv_map, proc_env)
    if env_cons_base:
        cons_raw["api_base"] = env_cons_base
    if env_cons_model:
        cons_raw["model_id"] = env_cons_model
    consolidator = ConsolidateConfig(**cons_raw)

    prim_secret, prim_source = _resolve_secret(primary.api_key_env, dotenv_map, proc_env)
    cons_secret, cons_source = _resolve_secret(consolidator.api_key_env, dotenv_map, proc_env)

    model_full_path = models_path / fallback.model_dir
    return ConfigSummary(
        root_dir=str(root),
        config_path=str(root / "config.toml"),
        config_exists=config_exists,
        env_path=str(root / ".env"),
        env_exists=env_exists,
        vault_initialized=vault_path.is_dir(),
        primary_embed=PrimaryEmbedSummary(
            provider=primary.provider,
            api_base=primary.api_base,
            model_id=primary.model_id,
            target_dim=primary.target_dim,
            supports_mrl=primary.supports_mrl,
            batch_size=primary.batch_size,
            timeout_s=primary.timeout_s,
            max_retries=primary.max_retries,
            api_key_env=primary.api_key_env,
            secret_set=bool(prim_secret),
            secret_masked=mask_secret(prim_secret),
            secret_source=prim_source,
        ),
        consolidator=ConsolidatorSummary(
            api_base=consolidator.api_base,
            model_id=consolidator.model_id,
            timeout_s=consolidator.timeout_s,
            max_retries=consolidator.max_retries,
            batch_limit=consolidator.batch_limit,
            min_confidence_auto=consolidator.min_confidence_auto,
            api_key_env=consolidator.api_key_env,
            secret_set=bool(cons_secret),
            secret_masked=mask_secret(cons_secret),
            secret_source=cons_source,
            min_batch_limit=consolidator.min_batch_limit,
            adaptive_batch_shrink=consolidator.adaptive_batch_shrink,
        ),
        offline_fallback=OfflineFallbackSummary(
            enabled=fallback.enabled,
            provider=fallback.provider,
            model_id=fallback.model_id,
            model_dir=fallback.model_dir,
            target_dim=fallback.target_dim,
            batch_size=fallback.batch_size,
            models_dir=str(models_path),
            model_path_exists=model_full_path.is_dir(),
        ),
    )


def read_config_summary(
    root_dir: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ConfigSummary:
    """Read current config.toml and .env without mutating process env; return masked summary."""
    root = resolve_root_dir(root_dir)
    proc_env = os.environ if env is None else env
    toml_path = root / "config.toml"
    env_path = root / ".env"
    raw_toml, _ = _read_toml_dict(toml_path)
    dotenv_map, _ = _read_dotenv_dict(env_path)
    return _build_summary_from_state(
        root,
        raw_toml,
        dotenv_map,
        proc_env,
        config_exists=toml_path.is_file(),
        env_exists=env_path.is_file(),
    )


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        rendered = repr(float(value))
        if "." not in rendered and "e" not in rendered.lower():
            rendered += ".0"
        return rendered
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    raise TypeError(f"Unsupported TOML value type: {type(value)!r}")


def _normalize_section_name(raw_header: str) -> str:
    return ".".join(part.strip() for part in raw_header.split("."))


def _update_toml_text(
    existing_text: str | None,
    section_updates: Mapping[str, Mapping[str, Any]],
) -> str:
    """Losslessly update specific keys in target TOML sections, preserving all other sections and comments."""
    filtered_updates = {sec: dict(kv) for sec, kv in section_updates.items() if kv}
    if not filtered_updates:
        return existing_text or ""

    if existing_text is None or not existing_text.strip():
        blocks: list[str] = []
        for sec, kv in filtered_updates.items():
            lines = [f"[{sec}]"]
            for key, val in kv.items():
                lines.append(f"{key} = {_format_toml_value(val)}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks) + "\n"

    # Preserve line ending style (default LF).
    newline = "\r\n" if "\r\n" in existing_text else "\n"
    lines = existing_text.splitlines()

    # Locate section line spans: list of (section_name, start_idx, end_idx_exclusive)
    spans: list[tuple[str | None, int, int]] = []
    current_sec: str | None = None
    start_idx = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("[["):
            spans.append((current_sec, start_idx, idx))
            current_sec = "__array_table__"
            start_idx = idx
            continue
        m = _SECTION_HEADER_RE.match(line)
        if m:
            spans.append((current_sec, start_idx, idx))
            current_sec = _normalize_section_name(m.group(1))
            start_idx = idx
    spans.append((current_sec, start_idx, len(lines)))

    handled_sections: set[str] = set()
    new_lines: list[str] = []

    for sec_name, s_idx, e_idx in spans:
        block = list(lines[s_idx:e_idx])
        if sec_name not in filtered_updates:
            new_lines.extend(block)
            continue

        handled_sections.add(sec_name)
        updates = filtered_updates[sec_name]
        remaining = dict(updates)

        # Replace existing keys in-place inside this section block.
        for b_idx in range(1, len(block)):
            line = block[b_idx]
            stripped = line.lstrip()
            if not stripped or stripped.startswith("#"):
                continue
            for key in list(remaining.keys()):
                if re.match(rf"^\s*{re.escape(key)}\s*=", line):
                    indent = line[: len(line) - len(stripped)]
                    block[b_idx] = f"{indent}{key} = {_format_toml_value(remaining.pop(key))}"
                    break

        # Insert any missing keys right after the last non-blank line in the section.
        if remaining:
            insert_at = len(block)
            while insert_at > 1 and not block[insert_at - 1].strip():
                insert_at -= 1
            additions = [f"{k} = {_format_toml_value(v)}" for k, v in remaining.items()]
            block[insert_at:insert_at] = additions

        new_lines.extend(block)

    # Append sections that did not exist in the original file.
    missing_sections = [sec for sec in filtered_updates if sec not in handled_sections]
    for sec in missing_sections:
        if new_lines and new_lines[-1].strip():
            new_lines.append("")
        new_lines.append(f"[{sec}]")
        for key, val in filtered_updates[sec].items():
            new_lines.append(f"{key} = {_format_toml_value(val)}")

    return newline.join(new_lines) + newline


def _update_dotenv_text(
    existing_text: str | None,
    secret_actions: Mapping[str, SecretAction],
) -> str:
    """Losslessly update targeted keys in .env while preserving comments and unrelated variables."""
    active_updates = {k: v for k, v in secret_actions.items() if v.action != "keep"}
    if not active_updates:
        return existing_text or ""

    newline = "\r\n" if (existing_text and "\r\n" in existing_text) else "\n"
    lines = existing_text.splitlines() if existing_text else []

    seen: set[str] = set()
    new_lines: list[str] = []
    for line in lines:
        m = _ENV_ASSIGN_RE.match(line)
        if m and m.group(2) in active_updates:
            prefix, key = m.group(1), m.group(2)
            act = active_updates[key]
            if key in seen:
                # Drop duplicate assignment for the same updated key so dotenv parsing is deterministic.
                continue
            seen.add(key)
            formatted = "" if act.action == "clear" else format_dotenv_value(act.value or "")
            new_lines.append(f"{prefix}{key}={formatted}")
        else:
            new_lines.append(line)

    for key, act in active_updates.items():
        if key not in seen:
            formatted = "" if act.action == "clear" else format_dotenv_value(act.value or "")
            new_lines.append(f"{key}={formatted}")

    return newline.join(new_lines) + newline


def _atomic_write_text(target: Path, content: str, *, restrict_mode: bool = False) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        if restrict_mode and os.name != "nt":
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
        os.replace(tmp_path, target)
        if restrict_mode and os.name != "nt":
            try:
                os.chmod(target, 0o600)
            except OSError:
                pass
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _validate_and_collect_updates(
    update: ConfigUpdateRequest,
) -> dict[str, dict[str, Any]]:
    errors: list[str] = []
    section_updates: dict[str, dict[str, Any]] = {
        "embedder.primary": {},
        "embedder.offline_fallback": {},
        "consolidator": {},
    }

    if update.primary_embed is not None:
        p = update.primary_embed
        p_sec = section_updates["embedder.primary"]
        if p.provider is not None:
            try:
                p_sec["provider"] = validate_non_empty_text(p.provider, field_name="primary.provider")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)
        if p.api_base is not None:
            try:
                p_sec["api_base"] = validate_api_base(p.api_base, field_name="primary.api_base")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)
        if p.model_id is not None:
            try:
                p_sec["model_id"] = validate_non_empty_text(p.model_id, field_name="primary.model_id")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)
        if p.target_dim is not None:
            try:
                p_sec["target_dim"] = validate_positive_int(p.target_dim, field_name="primary.target_dim")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)
        if p.supports_mrl is not None:
            if not isinstance(p.supports_mrl, bool):
                errors.append("primary.supports_mrl must be a boolean")
            else:
                p_sec["supports_mrl"] = p.supports_mrl
        if p.batch_size is not None:
            try:
                p_sec["batch_size"] = validate_positive_int(p.batch_size, field_name="primary.batch_size")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)
        if p.timeout_s is not None:
            try:
                p_sec["timeout_s"] = validate_positive_float(p.timeout_s, field_name="primary.timeout_s")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)
        if p.api_key_env is not None:
            try:
                p_sec["api_key_env"] = validate_env_var_name(p.api_key_env, field_name="primary.api_key_env")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)

    if update.consolidator is not None:
        c = update.consolidator
        c_sec = section_updates["consolidator"]
        if c.api_base is not None:
            try:
                c_sec["api_base"] = validate_api_base(c.api_base, field_name="consolidator.api_base")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)
        if c.model_id is not None:
            try:
                c_sec["model_id"] = validate_non_empty_text(c.model_id, field_name="consolidator.model_id")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)
        if c.timeout_s is not None:
            try:
                c_sec["timeout_s"] = validate_positive_float(c.timeout_s, field_name="consolidator.timeout_s")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)
        if c.batch_limit is not None:
            try:
                c_sec["batch_limit"] = validate_positive_int(c.batch_limit, field_name="consolidator.batch_limit")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)
        if c.min_batch_limit is not None:
            try:
                c_sec["min_batch_limit"] = validate_positive_int(
                    c.min_batch_limit, field_name="consolidator.min_batch_limit"
                )
            except ConfigValidationError as exc:
                errors.extend(exc.errors)
        if c.adaptive_batch_shrink is not None:
            if not isinstance(c.adaptive_batch_shrink, bool):
                errors.append("consolidator.adaptive_batch_shrink must be a boolean")
            else:
                c_sec["adaptive_batch_shrink"] = c.adaptive_batch_shrink
        if c.api_key_env is not None:
            try:
                c_sec["api_key_env"] = validate_env_var_name(c.api_key_env, field_name="consolidator.api_key_env")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)

    if update.offline_fallback is not None:
        f = update.offline_fallback
        f_sec = section_updates["embedder.offline_fallback"]
        if f.enabled is not None:
            if not isinstance(f.enabled, bool):
                errors.append("offline_fallback.enabled must be a boolean")
            else:
                f_sec["enabled"] = f.enabled
        if f.model_dir is not None:
            try:
                f_sec["model_dir"] = validate_non_empty_text(f.model_dir, field_name="offline_fallback.model_dir")
            except ConfigValidationError as exc:
                errors.extend(exc.errors)

    if errors:
        raise ConfigValidationError(errors)

    return section_updates


def _lookup_nested(data: Mapping[str, Any], dotted_section: str) -> Mapping[str, Any]:
    cur: Any = data
    for part in dotted_section.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return {}
        cur = cur[part]
    return cur if isinstance(cur, Mapping) else {}


def _verify_toml_lossless(
    old_parsed: Mapping[str, Any],
    new_parsed: Mapping[str, Any],
    section_updates: Mapping[str, Mapping[str, Any]],
) -> None:
    """Verify untouched top-level sections and keys survived the TOML rewrite intact."""
    touched_top = {sec.split(".")[0] for sec, kv in section_updates.items() if kv}
    for key, val in old_parsed.items():
        if key not in touched_top:
            if new_parsed.get(key) != val:
                raise RuntimeError(f"Lossless TOML check failed: section [{key}] was unexpectedly altered")
    for sec, kv in section_updates.items():
        if not kv:
            continue
        new_sec = _lookup_nested(new_parsed, sec)
        old_sec = _lookup_nested(old_parsed, sec)
        for orig_k, orig_v in old_sec.items():
            if orig_k not in kv and new_sec.get(orig_k) != orig_v:
                raise RuntimeError(
                    f"Lossless TOML check failed: untouched key {sec}.{orig_k} was unexpectedly altered"
                )
        for upd_k, upd_v in kv.items():
            if new_sec.get(upd_k) != upd_v:
                raise RuntimeError(
                    f"Lossless TOML check failed: updated key {sec}.{upd_k} did not round-trip"
                )


def apply_config_update(
    root_dir: str | Path | None,
    update: ConfigUpdateRequest,
    *,
    dry_run: bool = False,
    env: Mapping[str, str] | None = None,
) -> ConfigApplyResult:
    """Validate and atomically apply updates to config.toml and .env (or preview when dry_run=True)."""
    section_updates = _validate_and_collect_updates(update)

    root = resolve_root_dir(root_dir)
    proc_env = os.environ if env is None else env
    toml_path = root / "config.toml"
    env_path = root / ".env"

    old_toml_dict, old_toml_text = _read_toml_dict(toml_path)
    old_dotenv_map, old_dotenv_text = _read_dotenv_dict(env_path)

    # Determine effective env var names for primary & consolidator secrets.
    default_prim = PrimaryEmbedConfig()
    default_cons = ConsolidateConfig()
    old_prim_env = str(
        _lookup_nested(old_toml_dict, "embedder.primary").get("api_key_env", default_prim.api_key_env)
    )
    old_cons_env = str(
        _lookup_nested(old_toml_dict, "consolidator").get("api_key_env", default_cons.api_key_env)
    )
    eff_prim_env = str(section_updates["embedder.primary"].get("api_key_env", old_prim_env))
    eff_cons_env = str(section_updates["consolidator"].get("api_key_env", old_cons_env))

    old_cons_sec = _lookup_nested(old_toml_dict, "consolidator")
    eff_batch_limit = int(
        section_updates["consolidator"].get(
            "batch_limit", old_cons_sec.get("batch_limit", default_cons.batch_limit)
        )
    )
    eff_min_batch_limit = int(
        section_updates["consolidator"].get(
            "min_batch_limit", old_cons_sec.get("min_batch_limit", default_cons.min_batch_limit)
        )
    )
    if eff_min_batch_limit > eff_batch_limit:
        raise ConfigValidationError(
            [
                f"consolidator.min_batch_limit ({eff_min_batch_limit}) must be <= "
                f"consolidator.batch_limit ({eff_batch_limit})"
            ]
        )

    secret_actions: dict[str, SecretAction] = {}
    conflict_errors: list[str] = []

    def _merge_secret(env_var: str, action: SecretAction) -> None:
        if action.action == "keep":
            secret_actions.setdefault(env_var, action)
            return
        existing = secret_actions.get(env_var)
        if existing is None or existing.action == "keep":
            secret_actions[env_var] = action
            return
        if existing != action:
            conflict_errors.append(f"Conflicting secret updates for environment variable '{env_var}'")

    if update.primary_embed is not None:
        _merge_secret(eff_prim_env, update.primary_embed.secret)
    if update.consolidator is not None:
        _merge_secret(eff_cons_env, update.consolidator.secret)
    if conflict_errors:
        raise ConfigValidationError(conflict_errors)

    # Compute field-level changes for config.toml.
    default_fb = FallbackEmbedConfig()
    defaults_by_section: dict[str, Mapping[str, Any]] = {
        "embedder.primary": asdict(default_prim),
        "embedder.offline_fallback": asdict(default_fb),
        "consolidator": asdict(default_cons),
    }

    field_changes: list[ConfigFieldChange] = []
    effective_section_updates: dict[str, dict[str, Any]] = {}
    for sec, kv in section_updates.items():
        if not kv:
            continue
        old_sec = _lookup_nested(old_toml_dict, sec)
        sec_defaults = defaults_by_section[sec]
        changed_kv: dict[str, Any] = {}
        for key, new_val in kv.items():
            before_val = old_sec.get(key, sec_defaults.get(key))
            if key not in old_sec or before_val != new_val:
                field_changes.append(
                    ConfigFieldChange(section=sec, key=key, before=before_val, after=new_val)
                )
                changed_kv[key] = new_val
        if changed_kv:
            effective_section_updates[sec] = changed_kv

    config_changed = bool(effective_section_updates)
    new_toml_text = (
        _update_toml_text(old_toml_text, effective_section_updates)
        if config_changed
        else (old_toml_text or "")
    )
    new_toml_dict = tomllib.loads(new_toml_text) if new_toml_text.strip() else dict(old_toml_dict)
    if config_changed:
        _verify_toml_lossless(old_toml_dict, new_toml_dict, effective_section_updates)

    # Compute secret-level changes for .env (masked only).
    secret_changes: list[SecretChange] = []
    env_changed = False
    for env_var, act in secret_actions.items():
        before_val = old_dotenv_map.get(env_var, "")
        before_masked = mask_secret(before_val)
        if act.action == "keep":
            after_masked = before_masked
        elif act.action == "clear":
            after_masked = "<not set>"
            if before_val != "" or env_var not in old_dotenv_map:
                env_changed = True
        else:
            after_masked = mask_secret(act.value)
            if before_val != (act.value or ""):
                env_changed = True
        secret_changes.append(
            SecretChange(
                env_var=env_var,
                action=act.action,
                before_masked=before_masked,
                after_masked=after_masked,
            )
        )

    new_dotenv_text = (
        _update_dotenv_text(old_dotenv_text, secret_actions)
        if env_changed
        else (old_dotenv_text or "")
    )
    new_dotenv_map = (
        {
            k: (v if v is not None else "")
            for k, v in dotenv_values(stream=io.StringIO(new_dotenv_text)).items()
        }
        if new_dotenv_text.strip()
        else dict(old_dotenv_map)
    )

    applied = False
    if not dry_run:
        if config_changed:
            _atomic_write_text(toml_path, new_toml_text, restrict_mode=False)
            applied = True
        if env_changed:
            _atomic_write_text(env_path, new_dotenv_text, restrict_mode=True)
            applied = True

    summary = _build_summary_from_state(
        root,
        new_toml_dict,
        new_dotenv_map,
        proc_env,
        config_exists=toml_path.is_file() or (config_changed and not dry_run),
        env_exists=env_path.is_file() or (env_changed and not dry_run),
    )

    return ConfigApplyResult(
        root_dir=str(root),
        config_path=str(toml_path),
        env_path=str(env_path),
        dry_run=dry_run,
        applied=applied,
        config_changed=config_changed,
        env_changed=env_changed,
        field_changes=field_changes,
        secret_changes=secret_changes,
        summary=summary,
    )


def _is_local_api_base(api_base: str) -> bool:
    host = (urlsplit(api_base).hostname or "").lower()
    return host in _LOCALHOST_HOSTS


def _default_client_factory(api_key: str, base_url: str, timeout_s: float) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=0)


def probe_embedding_endpoint(
    *,
    api_base: str,
    model_id: str,
    target_dim: int,
    supports_mrl: bool,
    api_key: str,
    api_key_env: str = "MEMORY_API_KEY",
    timeout_s: float = 15.0,
    client_factory: ClientFactory | None = None,
) -> EmbedProbeResult:
    """Send a minimal embedding probe ('ping') and verify vector dimensionality."""
    effective_key = api_key.strip()
    if not effective_key:
        if _is_local_api_base(api_base):
            effective_key = "ollama"
        else:
            return EmbedProbeResult(
                ok=False,
                api_base=api_base,
                model_id=model_id,
                expected_dim=target_dim,
                observed_dim=None,
                dim_matches_config=None,
                latency_ms=None,
                error=f"Missing API key in '{api_key_env}'",
            )

    factory = client_factory or _default_client_factory
    start = time.perf_counter()
    try:
        client = factory(effective_key, api_base, timeout_s)
        kwargs: dict[str, Any] = {
            "model": model_id,
            "input": ["ping"],
            "encoding_format": "float",
        }
        if supports_mrl:
            kwargs["dimensions"] = target_dim
        resp = client.embeddings.create(**kwargs)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if not getattr(resp, "data", None):
            return EmbedProbeResult(
                ok=False,
                api_base=api_base,
                model_id=model_id,
                expected_dim=target_dim,
                observed_dim=None,
                dim_matches_config=None,
                latency_ms=elapsed_ms,
                error="Embedding endpoint returned empty data",
            )
        vec = resp.data[0].embedding
        observed_dim = len(vec)
        matches = observed_dim == target_dim
        warning = None
        if not matches:
            warning = (
                f"Observed embedding dimension ({observed_dim}) differs from configured "
                f"target_dim ({target_dim}). Update target_dim or check supports_mrl."
            )
        return EmbedProbeResult(
            ok=True,
            api_base=api_base,
            model_id=model_id,
            expected_dim=target_dim,
            observed_dim=observed_dim,
            dim_matches_config=matches,
            latency_ms=elapsed_ms,
            warning=warning,
        )
    except APITimeoutError as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return EmbedProbeResult(
            ok=False,
            api_base=api_base,
            model_id=model_id,
            expected_dim=target_dim,
            observed_dim=None,
            dim_matches_config=None,
            latency_ms=elapsed_ms,
            error=redact_secret_text(f"Request timed out: {exc}", secrets=[effective_key]),
        )
    except APIConnectionError as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return EmbedProbeResult(
            ok=False,
            api_base=api_base,
            model_id=model_id,
            expected_dim=target_dim,
            observed_dim=None,
            dim_matches_config=None,
            latency_ms=elapsed_ms,
            error=redact_secret_text(f"Connection failed: {exc}", secrets=[effective_key]),
        )
    except APIStatusError as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        detail = getattr(exc, "message", str(exc))
        return EmbedProbeResult(
            ok=False,
            api_base=api_base,
            model_id=model_id,
            expected_dim=target_dim,
            observed_dim=None,
            dim_matches_config=None,
            latency_ms=elapsed_ms,
            error=redact_secret_text(
                f"HTTP {exc.status_code}: {detail}", secrets=[effective_key]
            ),
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return EmbedProbeResult(
            ok=False,
            api_base=api_base,
            model_id=model_id,
            expected_dim=target_dim,
            observed_dim=None,
            dim_matches_config=None,
            latency_ms=elapsed_ms,
            error=redact_secret_text(str(exc), secrets=[effective_key]),
        )


def probe_consolidator_endpoint(
    *,
    api_base: str,
    model_id: str,
    api_key: str,
    api_key_env: str = "MEMORY_CONSOLIDATE_API_KEY",
    timeout_s: float = 15.0,
    client_factory: ClientFactory | None = None,
) -> ConsolidatorProbeResult:
    """Send a minimal chat completion probe (max_tokens=8) to verify connectivity and auth."""
    effective_key = api_key.strip()
    if not effective_key:
        if _is_local_api_base(api_base):
            effective_key = "ollama"
        else:
            return ConsolidatorProbeResult(
                ok=False,
                api_base=api_base,
                model_id=model_id,
                latency_ms=None,
                error=f"Missing API key in '{api_key_env}'",
            )

    factory = client_factory or _default_client_factory
    start = time.perf_counter()
    try:
        client = factory(effective_key, api_base, timeout_s)
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=8,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if not getattr(resp, "choices", None):
            return ConsolidatorProbeResult(
                ok=False,
                api_base=api_base,
                model_id=model_id,
                latency_ms=elapsed_ms,
                error="Chat endpoint returned empty choices",
            )
        return ConsolidatorProbeResult(
            ok=True,
            api_base=api_base,
            model_id=model_id,
            latency_ms=elapsed_ms,
        )
    except APITimeoutError as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return ConsolidatorProbeResult(
            ok=False,
            api_base=api_base,
            model_id=model_id,
            latency_ms=elapsed_ms,
            error=redact_secret_text(f"Request timed out: {exc}", secrets=[effective_key]),
        )
    except APIConnectionError as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return ConsolidatorProbeResult(
            ok=False,
            api_base=api_base,
            model_id=model_id,
            latency_ms=elapsed_ms,
            error=redact_secret_text(f"Connection failed: {exc}", secrets=[effective_key]),
        )
    except APIStatusError as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        detail = getattr(exc, "message", str(exc))
        return ConsolidatorProbeResult(
            ok=False,
            api_base=api_base,
            model_id=model_id,
            latency_ms=elapsed_ms,
            error=redact_secret_text(
                f"HTTP {exc.status_code}: {detail}", secrets=[effective_key]
            ),
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return ConsolidatorProbeResult(
            ok=False,
            api_base=api_base,
            model_id=model_id,
            latency_ms=elapsed_ms,
            error=redact_secret_text(str(exc), secrets=[effective_key]),
        )


def probe_endpoints(
    root_dir: str | Path | None = None,
    *,
    test_embed: bool = True,
    test_consolidator: bool = True,
    timeout_s: float = 15.0,
    client_factory: ClientFactory | None = None,
    env: Mapping[str, str] | None = None,
) -> ProbeReport:
    """Probe the configured primary embedding and/or consolidator endpoints."""
    root = resolve_root_dir(root_dir)
    proc_env = os.environ if env is None else env
    raw_toml, _ = _read_toml_dict(root / "config.toml")
    dotenv_map, _ = _read_dotenv_dict(root / ".env")
    summary = _build_summary_from_state(
        root,
        raw_toml,
        dotenv_map,
        proc_env,
        config_exists=(root / "config.toml").is_file(),
        env_exists=(root / ".env").is_file(),
    )

    embed_res: EmbedProbeResult | None = None
    if test_embed:
        prim_key, _ = _resolve_secret(summary.primary_embed.api_key_env, dotenv_map, proc_env)
        embed_res = probe_embedding_endpoint(
            api_base=summary.primary_embed.api_base,
            model_id=summary.primary_embed.model_id,
            target_dim=summary.primary_embed.target_dim,
            supports_mrl=summary.primary_embed.supports_mrl,
            api_key=prim_key,
            api_key_env=summary.primary_embed.api_key_env,
            timeout_s=timeout_s,
            client_factory=client_factory,
        )

    cons_res: ConsolidatorProbeResult | None = None
    if test_consolidator:
        cons_key, _ = _resolve_secret(summary.consolidator.api_key_env, dotenv_map, proc_env)
        cons_res = probe_consolidator_endpoint(
            api_base=summary.consolidator.api_base,
            model_id=summary.consolidator.model_id,
            api_key=cons_key,
            api_key_env=summary.consolidator.api_key_env,
            timeout_s=timeout_s,
            client_factory=client_factory,
        )

    return ProbeReport(embed=embed_res, consolidator=cons_res)
