"""Offline unit and CLI tests for the memloom configuration wizard."""

from __future__ import annotations

import io
import json
import math
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from dotenv import dotenv_values
from openai import APIConnectionError, APIStatusError, APITimeoutError

from agent_memory.cli import _run_configure_command, build_parser, main
from agent_memory.config import load_config
from agent_memory.config_wizard import (
    CONSOLIDATOR_PRESETS,
    EMBEDDING_PRESETS,
    ConfigUpdateRequest,
    ConfigValidationError,
    ConsolidatorUpdate,
    OfflineFallbackUpdate,
    PrimaryEmbedUpdate,
    SecretAction,
    apply_config_update,
    format_dotenv_value,
    list_presets,
    mask_secret,
    probe_consolidator_endpoint,
    probe_embedding_endpoint,
    probe_endpoints,
    read_config_summary,
    validate_api_base,
    validate_env_var_name,
    validate_positive_float,
    validate_positive_int,
    validate_secret_value,
)


def _synth_token(tag: str) -> str:
    # Constructed dynamically so static secret scanners do not mistake test fixtures for real keys.
    return "sk-" + tag + "0123456789abcdef9999"


# ---------------------------------------------------------------------------
# 1. Presets & Validation
# ---------------------------------------------------------------------------


def test_presets_catalog_completeness_and_serialization() -> None:
    assert {"openai", "dashscope", "siliconflow", "ollama", "custom"} <= set(EMBEDDING_PRESETS)
    assert {"openai", "deepseek", "dashscope", "openrouter", "ollama", "custom"} <= set(
        CONSOLIDATOR_PRESETS
    )

    assert EMBEDDING_PRESETS["openai"].target_dim == 1536
    assert EMBEDDING_PRESETS["openai"].supports_mrl is True
    assert EMBEDDING_PRESETS["dashscope"].provider == "dashscope"
    assert EMBEDDING_PRESETS["dashscope"].target_dim == 1024
    assert EMBEDDING_PRESETS["siliconflow"].supports_mrl is False
    assert EMBEDDING_PRESETS["ollama"].requires_api_key is False
    assert CONSOLIDATOR_PRESETS["deepseek"].model_id == "deepseek-chat"
    assert CONSOLIDATOR_PRESETS["openrouter"].api_base == "https://openrouter.ai/api/v1"

    serialized = list_presets()
    assert len(serialized["embedding"]) == len(EMBEDDING_PRESETS)
    assert len(serialized["consolidator"]) == len(CONSOLIDATOR_PRESETS)
    # Must be JSON-serializable for future Web UI consumption.
    json.dumps(serialized)


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "ftp://example.com/v1",
        "https://example.com/v1\nX=1",
        "https://example.com/v1\r",
        "https://user:pass@example.com/v1",
        "https://example.com/v1?key=123",
        "https://example.com/v1#frag",
        "https://example.com/has space",
        "not-a-url",
    ],
)
def test_validate_api_base_rejects_invalid_urls(bad_url: str) -> None:
    with pytest.raises(ConfigValidationError):
        validate_api_base(bad_url)


def test_validate_api_base_normalizes_trailing_slash() -> None:
    assert validate_api_base("https://api.openai.com/v1/") == "https://api.openai.com/v1"
    assert validate_api_base("http://localhost:11434/v1") == "http://localhost:11434/v1"


@pytest.mark.parametrize("bad_env", ["", "lower_case", "1START", "BAD-DASH", "BAD NAME", "GOOD\nINJECT"])
def test_validate_env_var_name_rejects_invalid(bad_env: str) -> None:
    with pytest.raises(ConfigValidationError):
        validate_env_var_name(bad_env)


def test_validate_numeric_and_secret_injection_guards() -> None:
    assert validate_positive_int(1536, field_name="target_dim") == 1536
    for bad_int in (0, -5, True, False):
        with pytest.raises(ConfigValidationError):
            validate_positive_int(bad_int, field_name="target_dim")  # type: ignore[arg-type]

    assert validate_positive_float(15.0, field_name="timeout_s") == 15.0
    for bad_float in (0.0, -1.5, math.nan, math.inf, True):
        with pytest.raises(ConfigValidationError):
            validate_positive_float(bad_float, field_name="timeout_s")  # type: ignore[arg-type]

    for bad_secret in ("abc\nOTHER=1", "abc\rOTHER=1", "abc\x00def"):
        with pytest.raises(ConfigValidationError):
            validate_secret_value(bad_secret)
        with pytest.raises(ConfigValidationError):
            SecretAction(action="set", value=bad_secret)


def test_mask_secret_rules() -> None:
    assert mask_secret(None) == "<not set>"
    assert mask_secret("") == "<not set>"
    assert mask_secret("   ") == "<not set>"
    assert mask_secret("short") == "***"
    assert mask_secret("123456789") == "***"
    assert mask_secret("abcdefghij") == "abc***ghij"
    tok = _synth_token("mask")
    masked = mask_secret(tok)
    assert masked == "sk-***9999"
    assert tok not in masked


# ---------------------------------------------------------------------------
# 2. Lossless config.toml & .env updates + dry_run
# ---------------------------------------------------------------------------


def test_lossless_config_toml_merge_preserves_other_sections_and_comments(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        """# User top comment
[paths]
vault_dir = "custom_vault"
cache_dir = "cache"
models_dir = "models"
logs_dir = "logs"

[embedder.primary]
provider = "openai-compatible"
api_base = "https://api.openai.com/v1"
api_key_env = "MEMORY_API_KEY"
model_id = "text-embedding-3-small"
weight_rev = "rev-custom-42"
target_dim = 1536
supports_mrl = true
max_retries = 5

[embedder.offline_fallback]
enabled = true
provider = "CPUExecutionProvider"
model_dir = "bge-small-zh-v1.5"

[consolidator]
api_base = "https://api.openai.com/v1"
api_key_env = "MEMORY_CONSOLIDATE_API_KEY"
model_id = "gpt-4o-mini"
batch_limit = 12
min_confidence_auto = 0.85

[triggers]
backlog_threshold = 42
max_age_hours = 12.5

[retrieval]
default_top_k = 12
scope_boost = 1.5

[archival]
min_age_days = 90.0

[maintenance]
vacuum_interval_days = 45.0

[vault_git]
auto_commit = false
author_name = "custom-bot"
""",
        encoding="utf-8",
    )

    req = ConfigUpdateRequest(
        primary_embed=PrimaryEmbedUpdate(
            provider="dashscope",
            api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model_id="text-embedding-v3",
            target_dim=1024,
            supports_mrl=True,
            batch_size=10,
        ),
        consolidator=ConsolidatorUpdate(
            api_base="https://api.deepseek.com/v1",
            model_id="deepseek-chat",
        ),
        offline_fallback=OfflineFallbackUpdate(enabled=False),
    )

    res = apply_config_update(tmp_path, req, dry_run=False, env={})
    assert res.applied is True
    assert res.config_changed is True
    assert res.env_changed is False

    written = config_path.read_text(encoding="utf-8")
    assert "# User top comment" in written
    parsed = tomllib.loads(written)
    assert parsed["paths"]["vault_dir"] == "custom_vault"
    assert parsed["triggers"]["backlog_threshold"] == 42
    assert parsed["retrieval"]["default_top_k"] == 12
    assert parsed["retrieval"]["scope_boost"] == 1.5
    assert parsed["archival"]["min_age_days"] == 90.0
    assert parsed["maintenance"]["vacuum_interval_days"] == 45.0
    assert parsed["vault_git"]["auto_commit"] is False
    assert parsed["vault_git"]["author_name"] == "custom-bot"
    # Untouched keys inside modified sections survived
    assert parsed["embedder"]["primary"]["weight_rev"] == "rev-custom-42"
    assert parsed["embedder"]["primary"]["max_retries"] == 5
    assert parsed["consolidator"]["batch_limit"] == 12
    assert parsed["consolidator"]["min_confidence_auto"] == 0.85
    # Updated keys took effect
    cfg = load_config(tmp_path, load_dotenv_file=False)
    assert cfg.primary_embed.provider == "dashscope"
    assert cfg.primary_embed.target_dim == 1024
    assert cfg.primary_embed.batch_size == 10
    assert cfg.consolidator.model_id == "deepseek-chat"
    assert cfg.fallback_embed.enabled is False


def test_dotenv_in_place_update_preserves_comments_quotes_and_keep_clear(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    existing_tok = _synth_token("existing")
    special_tok = 'p@ss #with "quotes" and $var \\slash'
    env_path.write_text(
        f"# Keep this comment\nUNRELATED_FLAG=enabled\nMEMORY_API_KEY={existing_tok}\n",
        encoding="utf-8",
    )

    # 1. Keep primary key, set consolidator key with special chars
    res1 = apply_config_update(
        tmp_path,
        ConfigUpdateRequest(
            primary_embed=PrimaryEmbedUpdate(secret=SecretAction(action="keep")),
            consolidator=ConsolidatorUpdate(
                secret=SecretAction(action="set", value=special_tok)
            ),
        ),
        dry_run=False,
        env={},
    )
    assert res1.applied is True
    assert res1.env_changed is True
    raw_text = env_path.read_text(encoding="utf-8")
    assert "# Keep this comment" in raw_text
    assert "UNRELATED_FLAG=enabled" in raw_text
    parsed = dotenv_values(stream=io.StringIO(raw_text))
    assert parsed["MEMORY_API_KEY"] == existing_tok
    assert parsed["MEMORY_CONSOLIDATE_API_KEY"] == special_tok
    # Result JSON must never contain plaintext tokens
    dumped = json.dumps(res1.to_dict())
    assert existing_tok not in dumped
    assert special_tok not in dumped

    # 2. Explicitly clear primary key
    res2 = apply_config_update(
        tmp_path,
        ConfigUpdateRequest(
            primary_embed=PrimaryEmbedUpdate(secret=SecretAction(action="clear")),
        ),
        dry_run=False,
        env={},
    )
    assert res2.env_changed is True
    parsed2 = dotenv_values(stream=io.StringIO(env_path.read_text(encoding="utf-8")))
    assert parsed2["MEMORY_API_KEY"] == ""
    assert parsed2["MEMORY_CONSOLIDATE_API_KEY"] == special_tok
    assert res2.summary.primary_embed.secret_set is False
    assert res2.summary.primary_embed.secret_masked == "<not set>"


def test_format_dotenv_value_roundtrip() -> None:
    samples = [
        "",
        "plain_token_123",
        "has spaces inside",
        'has "double" and \\backslash',
        "has#hash$dollar=eq;semi",
    ]
    for sample in samples:
        line = f"TEST_KEY={format_dotenv_value(sample)}\n"
        parsed = dotenv_values(stream=io.StringIO(line))
        assert parsed["TEST_KEY"] == sample


def test_dry_run_makes_zero_filesystem_writes(tmp_path: Path) -> None:
    target_root = tmp_path / "fresh_root"
    tok = _synth_token("dryrun")
    res = apply_config_update(
        target_root,
        ConfigUpdateRequest(
            primary_embed=PrimaryEmbedUpdate(
                api_base="https://api.openai.com/v1",
                model_id="text-embedding-3-small",
                target_dim=1536,
                secret=SecretAction(action="set", value=tok),
            ),
        ),
        dry_run=True,
        env={},
    )
    assert res.dry_run is True
    assert res.applied is False
    assert res.config_changed is True
    assert res.env_changed is True
    assert not target_root.exists()
    assert tok not in json.dumps(res.to_dict())


# ---------------------------------------------------------------------------
# 3. Connectivity Probing (100% Mocked, Offline)
# ---------------------------------------------------------------------------


def test_probe_endpoints_success_and_dim_mismatch(tmp_path: Path) -> None:
    tok = _synth_token("probeok")
    apply_config_update(
        tmp_path,
        ConfigUpdateRequest(
            primary_embed=PrimaryEmbedUpdate(
                api_base="https://api.openai.com/v1",
                model_id="text-embedding-3-small",
                target_dim=1536,
                supports_mrl=True,
                secret=SecretAction(action="set", value=tok),
            ),
            consolidator=ConsolidatorUpdate(
                api_base="https://api.deepseek.com/v1",
                model_id="deepseek-chat",
                secret=SecretAction(action="set", value=tok),
            ),
        ),
        dry_run=False,
        env={},
    )

    def _ok_factory(_key: str, _base: str, _timeout: float) -> Any:
        class _FakeClient:
            class embeddings:
                @staticmethod
                def create(**_kwargs: Any) -> Any:
                    return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1] * 1536)])

            class chat:
                class completions:
                    @staticmethod
                    def create(**_kwargs: Any) -> Any:
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

        return _FakeClient()

    rep = probe_endpoints(tmp_path, client_factory=_ok_factory, env={})
    assert rep.all_ok is True
    assert rep.embed is not None
    assert rep.embed.ok is True
    assert rep.embed.observed_dim == 1536
    assert rep.embed.dim_matches_config is True
    assert rep.embed.warning is None
    assert rep.consolidator is not None
    assert rep.consolidator.ok is True

    # Dimension mismatch warning
    def _mismatch_factory(_key: str, _base: str, _timeout: float) -> Any:
        class _FakeClient:
            class embeddings:
                @staticmethod
                def create(**_kwargs: Any) -> Any:
                    return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1] * 768)])

        return _FakeClient()

    mismatch = probe_embedding_endpoint(
        api_base="https://api.openai.com/v1",
        model_id="text-embedding-3-small",
        target_dim=1536,
        supports_mrl=True,
        api_key=tok,
        client_factory=_mismatch_factory,
    )
    assert mismatch.ok is True
    assert mismatch.observed_dim == 768
    assert mismatch.dim_matches_config is False
    assert mismatch.warning is not None and "768" in mismatch.warning and "1536" in mismatch.warning


def test_probe_handles_401_timeout_connection_and_redacts_secrets() -> None:
    tok = _synth_token("leakcheck")
    req = SimpleNamespace(method="POST", url="https://api.openai.com/v1/embeddings", headers={})
    resp_401 = SimpleNamespace(
        status_code=401, request=req, headers={}, history=[], next_request=None
    )

    def _auth_fail_factory(_key: str, _base: str, _timeout: float) -> Any:
        class _FakeClient:
            class embeddings:
                @staticmethod
                def create(**_kwargs: Any) -> Any:
                    raise APIStatusError(
                        f"Invalid key Bearer {tok} rejected",
                        response=resp_401,
                        body=None,
                    )

            class chat:
                class completions:
                    @staticmethod
                    def create(**_kwargs: Any) -> Any:
                        raise APITimeoutError(request=req)

        return _FakeClient()

    e_res = probe_embedding_endpoint(
        api_base="https://api.openai.com/v1",
        model_id="text-embedding-3-small",
        target_dim=1536,
        supports_mrl=True,
        api_key=tok,
        client_factory=_auth_fail_factory,
    )
    assert e_res.ok is False
    assert e_res.error is not None
    assert "401" in e_res.error
    assert tok not in e_res.error

    c_res = probe_consolidator_endpoint(
        api_base="https://api.openai.com/v1",
        model_id="gpt-4o-mini",
        api_key=tok,
        client_factory=_auth_fail_factory,
    )
    assert c_res.ok is False
    assert c_res.error is not None
    assert "timed out" in c_res.error.lower()

    def _conn_fail_factory(_key: str, _base: str, _timeout: float) -> Any:
        class _FakeClient:
            class embeddings:
                @staticmethod
                def create(**_kwargs: Any) -> Any:
                    raise APIConnectionError(message=f"unreachable with {tok}", request=req)

        return _FakeClient()

    conn_res = probe_embedding_endpoint(
        api_base="https://api.openai.com/v1",
        model_id="text-embedding-3-small",
        target_dim=1536,
        supports_mrl=False,
        api_key=tok,
        client_factory=_conn_fail_factory,
    )
    assert conn_res.ok is False
    assert conn_res.error is not None
    assert tok not in conn_res.error

    # Missing key on remote endpoint fails fast without network call; localhost allows empty key
    missing_res = probe_embedding_endpoint(
        api_base="https://api.openai.com/v1",
        model_id="text-embedding-3-small",
        target_dim=1536,
        supports_mrl=False,
        api_key="",
    )
    assert missing_res.ok is False
    assert missing_res.error is not None and "Missing API key" in missing_res.error

    def _local_ok_factory(key: str, _base: str, _timeout: float) -> Any:
        assert key == "ollama"

        class _FakeClient:
            class embeddings:
                @staticmethod
                def create(**_kwargs: Any) -> Any:
                    return SimpleNamespace(data=[SimpleNamespace(embedding=[0.2] * 768)])

        return _FakeClient()

    local_res = probe_embedding_endpoint(
        api_base="http://localhost:11434/v1",
        model_id="nomic-embed-text",
        target_dim=768,
        supports_mrl=False,
        api_key="",
        client_factory=_local_ok_factory,
    )
    assert local_res.ok is True
    assert local_res.dim_matches_config is True


# ---------------------------------------------------------------------------
# 4. CLI End-to-End Tests (non-interactive, --show, setup alias, interactive)
# ---------------------------------------------------------------------------


def test_cli_non_interactive_dry_run_apply_show_and_setup_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tok_emb = _synth_token("cliemb")
    tok_cons = _synth_token("clicons")
    monkeypatch.setenv("SRC_EMB_KEY", tok_emb)
    monkeypatch.setenv("SRC_CONS_KEY", tok_cons)
    monkeypatch.delenv("MEMORY_API_KEY", raising=False)
    monkeypatch.delenv("MEMORY_CONSOLIDATE_API_KEY", raising=False)

    # 1. Dry run via `configure` -> zero writes
    rc = main(
        [
            "--root",
            str(tmp_path),
            "configure",
            "--non-interactive",
            "--embed-preset",
            "dashscope",
            "--embed-key-from-env",
            "SRC_EMB_KEY",
            "--consolidate-preset",
            "deepseek",
            "--consolidate-key-from-env",
            "SRC_CONS_KEY",
            "--no-offline-enabled",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert tok_emb not in out
    assert tok_cons not in out
    data = json.loads(out)
    assert data["dry_run"] is True
    assert data["applied"] is False
    assert not (tmp_path / "config.toml").exists()
    assert not (tmp_path / ".env").exists()

    # 2. Apply via `setup` alias
    rc = main(
        [
            "--root",
            str(tmp_path),
            "setup",
            "--non-interactive",
            "--embed-preset",
            "dashscope",
            "--embed-key-from-env",
            "SRC_EMB_KEY",
            "--consolidate-preset",
            "deepseek",
            "--consolidate-key-from-env",
            "SRC_CONS_KEY",
            "--no-offline-enabled",
            "--json",
        ]
    )
    assert rc == 0
    out_apply = capsys.readouterr().out
    assert tok_emb not in out_apply
    assert tok_cons not in out_apply
    assert (tmp_path / "config.toml").is_file()
    assert (tmp_path / ".env").is_file()

    # 3. `--show --json` and `--show` text output are read-only and masked
    rc = main(["--root", str(tmp_path), "configure", "--show", "--json"])
    assert rc == 0
    show_out = capsys.readouterr().out
    assert tok_emb not in show_out
    assert tok_cons not in show_out
    show_data = json.loads(show_out)
    assert show_data["config"]["primary_embed"]["provider"] == "dashscope"
    assert show_data["config"]["primary_embed"]["secret_set"] is True
    assert show_data["config"]["primary_embed"]["secret_masked"] == "sk-***9999"
    assert show_data["config"]["consolidator"]["model_id"] == "deepseek-chat"
    assert show_data["config"]["offline_fallback"]["enabled"] is False

    rc = main(["--root", str(tmp_path), "configure", "--show"])
    assert rc == 0
    text_out = capsys.readouterr().out
    assert tok_emb not in text_out
    assert "sk-***9999" in text_out


def test_cli_non_interactive_validation_error_returns_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(
        [
            "--root",
            str(tmp_path),
            "configure",
            "--non-interactive",
            "--embed-base",
            "ftp://invalid.local",
            "--json",
        ]
    )
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["errors"]


def test_cli_interactive_wizard_full_flow_cancel_and_ctrl_c(tmp_path: Path) -> None:
    tok = _synth_token("inter")
    parser = build_parser()

    # Case A: Ctrl+C aborts cleanly with zero writes
    args_abort = parser.parse_args(["--root", str(tmp_path), "configure"])
    printed_abort: list[str] = []

    def _raise_ctrl_c(_prompt: str) -> str:
        raise KeyboardInterrupt

    rc = _run_configure_command(
        args_abort,
        input_fn=_raise_ctrl_c,
        getpass_fn=lambda _p: "",
        print_fn=printed_abort.append,
    )
    assert rc == 130
    assert not (tmp_path / "config.toml").exists()
    assert not (tmp_path / ".env").exists()

    # Case B: User walks through wizard and chooses 'n' at confirmation -> zero writes
    cancel_inputs = iter(
        [
            "1",  # Step 1: OpenAI preset
            "",   # api_base default
            "",   # model_id default
            "",   # target_dim default
            "",   # supports_mrl default
            "",   # api_key_env default
            "1",  # Step 2: Reuse primary endpoint & key
            "gpt-4o-mini",  # consolidator model_id
            "y",  # Step 3: enable offline fallback
            "",   # model_dir default
            "n",  # Step 4: decline write
        ]
    )
    printed_cancel: list[str] = []
    rc = _run_configure_command(
        args_abort,
        input_fn=lambda _p: next(cancel_inputs),
        getpass_fn=lambda _p: tok,
        print_fn=printed_cancel.append,
    )
    assert rc == 0
    assert not (tmp_path / "config.toml").exists()
    assert not (tmp_path / ".env").exists()
    assert tok not in "\n".join(printed_cancel)

    # Case C: User confirms write, runs mocked connectivity test, skips vault init
    confirm_inputs = iter(
        [
            "2",  # Step 1: DashScope preset
            "",   # api_base default
            "",   # model_id default
            "",   # target_dim default
            "",   # supports_mrl default
            "",   # api_key_env default
            "1",  # Step 2: Reuse primary endpoint & key
            "qwen-plus",  # consolidator model
            "n",  # Step 3: disable offline fallback
            "y",  # Step 4: confirm write
            "y",  # Step 5: run connectivity test
            "n",  # Step 5: skip vault init
        ]
    )
    printed_ok: list[str] = []

    def _ok_factory(_key: str, _base: str, _timeout: float) -> Any:
        class _FakeClient:
            class embeddings:
                @staticmethod
                def create(**_kwargs: Any) -> Any:
                    return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1] * 1024)])

            class chat:
                class completions:
                    @staticmethod
                    def create(**_kwargs: Any) -> Any:
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hi"))])

        return _FakeClient()

    rc = _run_configure_command(
        args_abort,
        input_fn=lambda _p: next(confirm_inputs),
        getpass_fn=lambda _p: tok,
        print_fn=printed_ok.append,
        client_factory=_ok_factory,
    )
    assert rc == 0
    joined = "\n".join(printed_ok)
    assert tok not in joined
    assert "[embedder.primary] OK" in joined
    assert "[consolidator] OK" in joined
    summary = read_config_summary(tmp_path, env={})
    assert summary.primary_embed.provider == "dashscope"
    assert summary.primary_embed.target_dim == 1024
    assert summary.primary_embed.secret_set is True
    assert summary.consolidator.api_base == summary.primary_embed.api_base
    assert summary.consolidator.api_key_env == summary.primary_embed.api_key_env
    assert summary.consolidator.model_id == "qwen-plus"
    assert summary.offline_fallback.enabled is False
