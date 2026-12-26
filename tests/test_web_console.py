"""End-to-end tests for the local loopback Web console (`memloom web`)."""

from __future__ import annotations

import http.client
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

from agent_memory.cli import main as cli_main
from agent_memory.config import load_config
from agent_memory.consolidator import (
    ConsolidationLLMOutput,
    ProposedFactPayload,
    ProposedReviewPayload,
    run_consolidation,
)
from agent_memory.git_vault import ensure_vault_git_repo
from agent_memory.service import MemoryService
from agent_memory.web_server import MemloomWebServer, validate_loopback_host

_DUMMY_EMBED_KEY = "sk-test-embed-secret-1234567890"
_DUMMY_CONS_KEY = "sk-test-cons-secret-0987654321"
_DUMMY_NEW_KEY = "sk-test-updated-secret-abcdef1234"
_DUMMY_BAD_KEY = "sk-test-rejected-secret-xyz987654"
_DUMMY_EMBED_BASE = "https://embed.example.invalid/v1"
_DUMMY_CONS_BASE = "https://chat.example.invalid/v1"


@pytest.fixture(autouse=True)
def _isolate_api_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent ambient or prior-test API keys from triggering outbound network calls."""
    for var in (
        "MEMORY_API_KEY",
        "MEMORY_CONSOLIDATE_API_KEY",
        "MEMORY_API_BASE",
        "MEMORY_EMBED_MODEL",
        "MEMORY_EMBED_DIM",
        "MEMORY_CONSOLIDATE_API_BASE",
        "MEMORY_CONSOLIDATE_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)


def _init_workspace(tmp_path: Path, *, extra_toml: str = "", dotenv_text: str = "") -> Any:
    config_text = (
        """# Leading workspace comment preserved across config updates
[paths]
vault_dir = "vault"

[embedder.primary]
provider = "openai-compatible"
api_base = "https://embed.example.invalid/v1"
model_id = "text-embedding-test"
target_dim = 4
supports_mrl = false
batch_size = 8
timeout_s = 12.0
api_key_env = "MEMORY_API_KEY"

[embedder.offline_fallback]
enabled = false
model_dir = "local-fallback"

[consolidator]
api_base = "https://chat.example.invalid/v1"
model_id = "test-chat-model"
timeout_s = 20.0
batch_limit = 12
min_batch_limit = 2
adaptive_batch_shrink = true
api_key_env = "MEMORY_CONSOLIDATE_API_KEY"

[triggers]
backlog_threshold = 50
max_consecutive_failures = 3

[custom_keep_section]
# Untouched comment
note = "preserve-me"
"""
        + extra_toml
    )
    (tmp_path / "config.toml").write_text(config_text, encoding="utf-8")
    if dotenv_text:
        (tmp_path / ".env").write_text(dotenv_text, encoding="utf-8")
    cfg = load_config(tmp_path, load_dotenv_file=False)
    ensure_vault_git_repo(cfg)
    MemoryService(cfg)
    return cfg


def _raw_request(
    server: MemloomWebServer,
    method: str,
    path: str,
    *,
    body: Mapping[str, Any] | bytes | None = None,
    headers: Mapping[str, str] | None = None,
    host_header: str | None = None,
) -> tuple[int, http.client.HTTPMessage, str]:
    conn = http.client.HTTPConnection(server.host, server.bound_port, timeout=10.0)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        effective_host = (
            host_header if host_header is not None else f"{server.host}:{server.bound_port}"
        )
        conn.putheader("Host", effective_host)

        payload_bytes: bytes | None = None
        if body is not None:
            if isinstance(body, bytes):
                payload_bytes = body
            else:
                payload_bytes = json.dumps(body).encode("utf-8")
            conn.putheader("Content-Length", str(len(payload_bytes)))
            if not headers or "Content-Type" not in headers:
                conn.putheader("Content-Type", "application/json")

        if headers:
            for key, value in headers.items():
                conn.putheader(key, value)

        conn.endheaders(payload_bytes)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, resp.headers, raw
    finally:
        conn.close()


def _authed_headers(server: MemloomWebServer) -> dict[str, str]:
    return {
        "Origin": f"http://{server.host}:{server.bound_port}",
        "X-Memloom-Token": server.token,
    }


def _assert_no_leakage(
    raw_texts: list[str],
    *,
    secrets: list[str],
    root_path: Path,
) -> None:
    forbidden_paths = {
        str(root_path),
        str(root_path).replace("\\", "/"),
        str(root_path.resolve()),
        str(root_path.resolve()).replace("\\", "/"),
    }
    for text in raw_texts:
        for secret in secrets:
            if secret:
                assert secret not in text, f"Plaintext secret leaked in response: {text[:240]}"
        for path_variant in forbidden_paths:
            if path_variant:
                assert path_variant not in text, f"Host path leaked in response: {text[:240]}"
                assert path_variant.replace("\\", "\\\\") not in text, (
                    f"Escaped host path leaked in response: {text[:240]}"
                )


def _make_fake_client_factory(expected_dim: int = 4):
    class _FakeEmbeddings:
        def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(data=[SimpleNamespace(embedding=[0.25] * expected_dim)])

    class _FakeChatCompletions:
        def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="pong"))]
            )

    class _FakeChat:
        completions = _FakeChatCompletions()

    class _FakeClient:
        embeddings = _FakeEmbeddings()
        chat = _FakeChat()

    calls: list[tuple[str, str, float]] = []

    def _factory(api_key: str, base_url: str, timeout_s: float) -> _FakeClient:
        calls.append((api_key, base_url, timeout_s))
        return _FakeClient()

    _factory.calls = calls  # type: ignore[attr-defined]
    return _factory


# ---------------------------------------------------------------------------
# 1. Loopback binding enforcement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_host", "expected"),
    [
        ("127.0.0.1", "127.0.0.1"),
        ("localhost", "localhost"),
        ("::1", "::1"),
        ("[::1]", "::1"),
        ("  127.0.0.1  ", "127.0.0.1"),
    ],
)
def test_validate_loopback_host_accepts_loopback(raw_host: str, expected: str) -> None:
    assert validate_loopback_host(raw_host) == expected


@pytest.mark.parametrize(
    "bad_host",
    [
        "0.0.0.0",
        "::",
        "192.168.1.50",
        "10.0.0.5",
        "example.com",
        "",
        "   ",
    ],
)
def test_validate_loopback_host_rejects_non_loopback(bad_host: str) -> None:
    with pytest.raises(ValueError):
        validate_loopback_host(bad_host)


def test_server_and_cli_reject_non_loopback_bind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError):
        MemloomWebServer(tmp_path, host="0.0.0.0", port=0, env={})

    code = cli_main(["--root", str(tmp_path), "web", "--host", "0.0.0.0", "--no-browser"])
    assert code == 2
    err = capsys.readouterr().err
    assert "loopback" in err.lower()


# ---------------------------------------------------------------------------
# 2. Index HTML, security headers, DNS rebinding, CSRF & method gates
# ---------------------------------------------------------------------------


def test_index_security_headers_and_csrf_meta_token(tmp_path: Path) -> None:
    with MemloomWebServer(tmp_path, host="127.0.0.1", port=0, env={}) as server:
        status, headers, body = _raw_request(server, "GET", "/")
        assert status == 200
        assert headers.get("X-Frame-Options") == "DENY"
        assert headers.get("X-Content-Type-Options") == "nosniff"
        assert headers.get("Cache-Control") == "no-store"
        csp = headers.get("Content-Security-Policy")
        assert csp and "frame-ancestors 'none'" in csp and "default-src 'self'" in csp

        match = re.search(
            r'<meta\s+name="memloom-csrf-token"\s+content="([^"]+)"\s*>',
            body,
        )
        assert match is not None
        assert match.group(1) == server.token


def test_dns_rebinding_defense_rejects_invalid_host_header(tmp_path: Path) -> None:
    with MemloomWebServer(tmp_path, host="127.0.0.1", port=0, env={}) as server:
        for bad_host in ("evil.example:1234", "127.0.0.1:9999"):
            status, _headers, body = _raw_request(
                server, "GET", "/api/health", host_header=bad_host
            )
            assert status == 403
            data = json.loads(body)
            assert data["ok"] is False
            assert "host" in data["error"].lower()


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/config",
        "/api/memories/evt_dummy/lifecycle",
        "/api/reviews/rev_dummy/decision",
    ],
)
def test_write_security_gates_on_post_endpoints(tmp_path: Path, endpoint: str) -> None:
    _init_workspace(tmp_path)
    with MemloomWebServer(tmp_path, host="127.0.0.1", port=0, env={}) as server:
        valid_origin = f"http://{server.host}:{server.bound_port}"
        cases = [
            ("missing_token", {"Origin": valid_origin}),
            ("wrong_token", {"Origin": valid_origin, "X-Memloom-Token": "wrong-token"}),
            ("missing_origin_and_referer", {"X-Memloom-Token": server.token}),
            ("null_origin", {"Origin": "null", "X-Memloom-Token": server.token}),
            (
                "non_loopback_origin",
                {"Origin": "https://evil.example", "X-Memloom-Token": server.token},
            ),
            (
                "wrong_port_origin",
                {"Origin": "http://127.0.0.1:9999", "X-Memloom-Token": server.token},
            ),
        ]
        for label, hdrs in cases:
            status, _resp_hdrs, raw = _raw_request(
                server, "POST", endpoint, body={}, headers=hdrs
            )
            assert status == 403, f"{endpoint} failed gate '{label}': got {status} ({raw})"
            assert json.loads(raw)["ok"] is False


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
def test_disallowed_http_methods_return_405(tmp_path: Path, method: str) -> None:
    _init_workspace(tmp_path)
    with MemloomWebServer(tmp_path, host="127.0.0.1", port=0, env={}) as server:
        status, _headers, raw = _raw_request(
            server,
            method,
            "/api/config",
            body={},
            headers=_authed_headers(server),
        )
        assert status == 405
        assert json.loads(raw)["ok"] is False


# ---------------------------------------------------------------------------
# 3. Health, Doctor & tick circuit reset
# ---------------------------------------------------------------------------


def test_health_before_init_and_after_seeded_tick_failure(tmp_path: Path) -> None:
    collected_raw: list[str] = []
    # Before init: uninitialized vault still returns ok: true.
    with MemloomWebServer(tmp_path, host="127.0.0.1", port=0, env={}) as server:
        status, _hdrs, raw = _raw_request(server, "GET", "/api/health")
        collected_raw.append(raw)
        assert status == 200
        payload = json.loads(raw)
        assert payload["ok"] is True
        assert payload["initialized"] is False
        assert payload["status"] is None
        assert payload["doctor"] is None

    # After init + seeded tick circuit-open failure state.
    cfg = _init_workspace(tmp_path)
    tick_state_path = cfg.paths.cache_dir / "tick_state.json"
    tick_state_path.parent.mkdir(parents=True, exist_ok=True)
    tick_state_path.write_text(
        json.dumps(
            {
                "consecutive_failures": 3,
                "last_failure_at": "2026-12-20T00:00:00Z",
                "next_retry_after": "2026-12-20T01:00:00Z",
                "last_error": f"Auth failed with {_DUMMY_CONS_KEY}",
                "last_status": "failed",
                "last_success_at": None,
                "circuit_open": True,
                "circuit_state": "open",
                "effective_batch_limit": 4,
                "last_failure_kind": "http_524",
                "last_http_status": 524,
                "last_failure_diagnostic": {"failure_kind": "http_524"},
            }
        ),
        encoding="utf-8",
    )

    with MemloomWebServer(tmp_path, host="127.0.0.1", port=0, env={}) as server:
        status, _hdrs, raw = _raw_request(server, "GET", "/api/health")
        collected_raw.append(raw)
        assert status == 200
        data = json.loads(raw)
        assert data["ok"] is True
        assert data["initialized"] is True
        assert isinstance(data["status"], dict)
        doctor = data["doctor"]
        assert isinstance(doctor, dict)
        assert "tick_consolidator" in doctor["checks"]
        assert "pending_embed" in doctor["checks"]
        assert "dead_letters" in doctor["checks"]["pending_embed"] or isinstance(
            doctor["checks"]["pending_embed"], dict
        )
        assert data["tick_state"]["circuit_open"] is True
        assert data["tick_state"]["effective_batch_limit"] == 4
        assert data["tick_alert"] is not None
        assert data["tick_alert"]["severity"] == "critical"

        # Reset circuit state cleanly via POST /api/tick/reset-circuit.
        status_r, _hdrs_r, raw_r = _raw_request(
            server,
            "POST",
            "/api/tick/reset-circuit",
            body={"reset_batch_limit": True},
            headers=_authed_headers(server),
        )
        collected_raw.append(raw_r)
        assert status_r == 200
        reset_data = json.loads(raw_r)
        assert reset_data["ok"] is True
        assert reset_data["tick_state"]["circuit_open"] is False
        assert reset_data["tick_state"]["consecutive_failures"] == 0
        assert reset_data["tick_state"]["effective_batch_limit"] == 12

        status_after, _hdrs_a, raw_after = _raw_request(server, "GET", "/api/health")
        collected_raw.append(raw_after)
        assert status_after == 200
        after_data = json.loads(raw_after)
        assert after_data["tick_state"]["circuit_open"] is False
        assert after_data["tick_alert"] is None

    _assert_no_leakage(collected_raw, secrets=[_DUMMY_CONS_KEY], root_path=tmp_path)


# ---------------------------------------------------------------------------
# 4. Config Center: GET, dry-run, atomic save, validation, probe
# ---------------------------------------------------------------------------


def test_config_center_crud_validation_and_probe(tmp_path: Path) -> None:
    dotenv_initial = (
        "# Existing dotenv comment\n"
        f"MEMORY_API_KEY={_DUMMY_EMBED_KEY}\n"
        f"MEMORY_CONSOLIDATE_API_KEY={_DUMMY_CONS_KEY}\n"
        "UNRELATED_FLAG=keep\n"
    )
    _init_workspace(tmp_path, dotenv_text=dotenv_initial)
    toml_path = tmp_path / "config.toml"
    env_path = tmp_path / ".env"
    orig_toml = toml_path.read_text(encoding="utf-8")
    orig_env = env_path.read_text(encoding="utf-8")

    fake_factory = _make_fake_client_factory(expected_dim=4)
    collected_raw: list[str] = []
    all_secrets = [_DUMMY_EMBED_KEY, _DUMMY_CONS_KEY, _DUMMY_NEW_KEY, _DUMMY_BAD_KEY]

    with MemloomWebServer(
        tmp_path,
        host="127.0.0.1",
        port=0,
        client_factory=fake_factory,
        env={},
    ) as server:
        # GET /api/config returns masked secrets and no paths.
        status, _h, raw = _raw_request(server, "GET", "/api/config")
        collected_raw.append(raw)
        assert status == 200
        cfg_data = json.loads(raw)
        assert cfg_data["ok"] is True
        prim = cfg_data["summary"]["primary_embed"]
        assert prim["secret_set"] is True
        assert "***" in prim["secret_masked"]
        assert prim["secret_masked"] != _DUMMY_EMBED_KEY
        assert cfg_data["summary"]["consolidator"]["secret_set"] is True
        assert "***" in cfg_data["summary"]["consolidator"]["secret_masked"]
        assert "presets" in cfg_data

        # Dry-run preview must NOT mutate files and must NOT echo plaintext secret.
        dry_payload = {
            "dry_run": True,
            "primary_embed": {
                "api_base": _DUMMY_EMBED_BASE,
                "secret": {"action": "set", "value": _DUMMY_NEW_KEY},
            },
            "consolidator": {
                "batch_limit": 20,
                "min_batch_limit": 4,
                "adaptive_batch_shrink": False,
            },
        }
        status_d, _h, raw_d = _raw_request(
            server,
            "POST",
            "/api/config",
            body=dry_payload,
            headers=_authed_headers(server),
        )
        collected_raw.append(raw_d)
        assert status_d == 200
        dry_res = json.loads(raw_d)
        assert dry_res["ok"] is True
        assert dry_res["dry_run"] is True
        assert dry_res["applied"] is False
        changed_keys = {(c["section"], c["key"]) for c in dry_res["field_changes"]}
        assert ("consolidator", "batch_limit") in changed_keys
        assert ("consolidator", "min_batch_limit") in changed_keys
        assert ("consolidator", "adaptive_batch_shrink") in changed_keys
        assert any(
            sc["env_var"] == "MEMORY_API_KEY" and sc["action"] == "set" and "***" in sc["after_masked"]
            for sc in dry_res["secret_changes"]
        )
        assert toml_path.read_text(encoding="utf-8") == orig_toml
        assert env_path.read_text(encoding="utf-8") == orig_env

        # Real save atomically updates config.toml + .env while preserving untouched comments/sections.
        save_payload = dict(dry_payload, dry_run=False)
        status_s, _h, raw_s = _raw_request(
            server,
            "POST",
            "/api/config",
            body=save_payload,
            headers=_authed_headers(server),
        )
        collected_raw.append(raw_s)
        assert status_s == 200
        save_res = json.loads(raw_s)
        assert save_res["ok"] is True
        assert save_res["applied"] is True
        assert save_res["config_changed"] is True
        assert save_res["env_changed"] is True

        new_toml_text = toml_path.read_text(encoding="utf-8")
        assert "# Leading workspace comment preserved across config updates" in new_toml_text
        assert "[custom_keep_section]" in new_toml_text
        assert "# Untouched comment" in new_toml_text
        assert 'note = "preserve-me"' in new_toml_text
        assert "batch_limit = 20" in new_toml_text
        assert "min_batch_limit = 4" in new_toml_text
        assert "adaptive_batch_shrink = false" in new_toml_text

        new_env_text = env_path.read_text(encoding="utf-8")
        assert "# Existing dotenv comment" in new_env_text
        assert "UNRELATED_FLAG=keep" in new_env_text
        assert f"MEMORY_API_KEY={_DUMMY_NEW_KEY}" in new_env_text
        assert f"MEMORY_CONSOLIDATE_API_KEY={_DUMMY_CONS_KEY}" in new_env_text

        # Validation rejections (400) without leaking submitted secret.
        invalid_payloads = [
            {
                "consolidator": {
                    "batch_limit": 5,
                    "min_batch_limit": 10,
                    "secret": {"action": "set", "value": _DUMMY_BAD_KEY},
                }
            },
            {
                "offline_fallback": {"model_dir": "../escape"},
                "primary_embed": {"secret": {"action": "set", "value": _DUMMY_BAD_KEY}},
            },
            {
                "primary_embed": {
                    "api_base": "ftp://embed.example.invalid/v1",
                    "secret": {"action": "set", "value": _DUMMY_BAD_KEY},
                }
            },
        ]
        for bad_body in invalid_payloads:
            st_bad, _h, raw_bad = _raw_request(
                server,
                "POST",
                "/api/config",
                body=bad_body,
                headers=_authed_headers(server),
            )
            collected_raw.append(raw_bad)
            assert st_bad == 400, f"Expected 400 for {bad_body}, got {st_bad}: {raw_bad}"
            assert json.loads(raw_bad)["ok"] is False

        # Probe endpoint using injected fake client_factory.
        st_probe, _h, raw_probe = _raw_request(
            server,
            "POST",
            "/api/config/probe",
            body={"test_embed": True, "test_consolidator": True, "timeout_s": 5},
            headers=_authed_headers(server),
        )
        collected_raw.append(raw_probe)
        assert st_probe == 200
        probe_res = json.loads(raw_probe)
        assert probe_res["ok"] is True
        assert probe_res["all_ok"] is True
        assert probe_res["embed"]["ok"] is True
        assert probe_res["embed"]["dim_matches_config"] is True
        assert probe_res["consolidator"]["ok"] is True
        assert len(fake_factory.calls) == 2

    _assert_no_leakage(collected_raw, secrets=all_secrets, root_path=tmp_path)


# ---------------------------------------------------------------------------
# 5. Memory Browser: browse/search/filters/badges/detail/lifecycle
# ---------------------------------------------------------------------------


def test_memory_browser_filters_badges_detail_and_lifecycle(tmp_path: Path) -> None:
    cfg = _init_workspace(tmp_path)
    svc = MemoryService(cfg)

    # Normal global episodic item.
    normal_res = svc.write_memory(
        "quantum-lattice benchmark baseline latency notes",
        layer="episodic",
        title="Normal Global Note",
        tags=["bench"],
        allow_embed_inline=False,
    )
    normal_id = normal_res["id"]

    # Local-only episodic item.
    local_res = svc.write_memory(
        "quantum-lattice private local notebook entry",
        layer="episodic",
        title="Private Local Note",
        local_only=True,
        allow_embed_inline=False,
    )
    local_id = local_res["id"]

    # Scoped episodic item (project/alpha).
    scoped_res = svc.write_memory(
        "quantum-lattice alpha scoped deployment memo",
        layer="episodic",
        title="Alpha Scoped Note",
        scope="project/alpha",
        allow_embed_inline=False,
    )
    scoped_id = scoped_res["id"]

    # Archived episodic item.
    archived_res = svc.write_memory(
        "quantum-lattice retired archive note",
        layer="episodic",
        title="Archived Note",
        allow_embed_inline=False,
    )
    archived_id = archived_res["id"]
    svc.set_lifecycle(archived_id, "archive", reason="cleanup", actor="test")

    # Seed an expired semantic item (valid_to in the past) via consolidation.
    seed_exp_src = svc.write_memory(
        "quantum-lattice legacy release retired on 2020-01-01",
        layer="episodic",
        title="Legacy Release Source",
        allow_embed_inline=False,
    )
    exp_llm = ConsolidationLLMOutput(
        facts=[
            ProposedFactPayload(
                topic_slug="legacy-policy",
                title="Expired Semantic Policy",
                claim="quantum-lattice legacy release policy expired long ago.",
                l0_summary="quantum-lattice expired semantic fact",
                l1_outline=["expired 2020-01-01"],
                tags=["legacy"],
                source_ids=[seed_exp_src["id"]],
                confidence=0.95,
                valid_to="2020-01-01T00:00:00Z",
            )
        ],
        review_proposals=[],
        notes="seed expired fact",
    )
    run_consolidation(cfg, svc.store, llm_output_override=exp_llm)
    all_rows = svc.store.list_items_with_usage(layers=["semantic"], read_only=True)
    expired_id = next(r["id"] for r in all_rows if r.get("title") == "Expired Semantic Policy")

    # Approved procedural rule.
    proc_res = svc.write_memory(
        "Always run quantum-lattice smoke verification before tagging.",
        layer="procedural",
        title="Smoke Verification Rule",
        topic_hint="smoke-rule",
        source_agent="maintainer",
        allow_embed_inline=False,
    )
    proc_id = proc_res["id"]

    collected_raw: list[str] = []
    with MemloomWebServer(tmp_path, host="127.0.0.1", port=0, env={}) as server:
        # Empty query browse hides archived & expired by default.
        st, _h, raw = _raw_request(server, "GET", "/api/memories?top_k=50")
        collected_raw.append(raw)
        assert st == 200
        browse = json.loads(raw)
        assert browse["ok"] is True
        assert browse["mode_used"] == "browse"
        browse_ids = {item["item_id"] for item in browse["items"]}
        assert {normal_id, local_id, scoped_id, proc_id}.issubset(browse_ids)
        assert archived_id not in browse_ids
        assert expired_id not in browse_ids

        # Explicit flags and badges on browse response.
        by_id = {item["item_id"]: item for item in browse["items"]}
        assert by_id[local_id]["local_only"] is True
        assert "local_only" in by_id[local_id]["badges"]
        assert by_id[proc_id]["procedural_rule"] is True
        assert "procedural_rule" in by_id[proc_id]["badges"]

        # Search across mode=fts, mode=local, mode=hybrid.
        for mode in ("fts", "local", "hybrid"):
            st_m, _h, raw_m = _raw_request(
                server, "GET", f"/api/memories?q=quantum-lattice&mode={mode}&top_k=50"
            )
            collected_raw.append(raw_m)
            assert st_m == 200
            m_data = json.loads(raw_m)
            assert m_data["ok"] is True
            assert len(m_data["items"]) >= 1
            m_by_id = {item["item_id"]: item for item in m_data["items"]}
            if mode == "local":
                assert local_id in m_by_id
                assert m_by_id[local_id]["local_only"] is True
            if proc_id in m_by_id:
                assert m_by_id[proc_id]["procedural_rule"] is True
                assert "procedural_rule" in m_by_id[proc_id]["badges"]

        # Scope filtering: strict_scope=0 includes global, strict_scope=1 excludes global.
        st_s0, _h, raw_s0 = _raw_request(
            server,
            "GET",
            "/api/memories?scope=project/alpha&strict_scope=0&top_k=50",
        )
        collected_raw.append(raw_s0)
        assert st_s0 == 200
        ids_s0 = {item["item_id"] for item in json.loads(raw_s0)["items"]}
        assert scoped_id in ids_s0
        assert normal_id in ids_s0

        st_s1, _h, raw_s1 = _raw_request(
            server,
            "GET",
            "/api/memories?scope=project/alpha&strict_scope=1&top_k=50",
        )
        collected_raw.append(raw_s1)
        assert st_s1 == 200
        ids_s1 = {item["item_id"] for item in json.loads(raw_s1)["items"]}
        assert ids_s1 == {scoped_id}

        # include_archived=0 vs 1 and include_expired=0 vs 1.
        st_a1, _h, raw_a1 = _raw_request(
            server, "GET", "/api/memories?include_archived=1&top_k=50"
        )
        collected_raw.append(raw_a1)
        assert archived_id in {item["item_id"] for item in json.loads(raw_a1)["items"]}

        st_e1, _h, raw_e1 = _raw_request(
            server, "GET", "/api/memories?include_expired=1&top_k=50"
        )
        collected_raw.append(raw_e1)
        assert expired_id in {item["item_id"] for item in json.loads(raw_e1)["items"]}

        # Detail endpoint + 404 on unknown ID.
        st_det, _h, raw_det = _raw_request(server, "GET", f"/api/memories/{proc_id}")
        collected_raw.append(raw_det)
        assert st_det == 200
        det = json.loads(raw_det)["item"]
        assert det["item_id"] == proc_id
        assert det["procedural_rule"] is True
        assert "procedural_rule" in det["badges"]

        st_404, _h, raw_404 = _raw_request(server, "GET", "/api/memories/evt_missing_id")
        collected_raw.append(raw_404)
        assert st_404 == 404
        assert json.loads(raw_404)["ok"] is False

        # Lifecycle mutations: pin -> unpin -> archive -> unarchive.
        for action in ("pin", "unpin", "archive", "unarchive"):
            st_lc, _h, raw_lc = _raw_request(
                server,
                "POST",
                f"/api/memories/{normal_id}/lifecycle",
                body={"action": action, "reason": f"test-{action}"},
                headers=_authed_headers(server),
            )
            collected_raw.append(raw_lc)
            assert st_lc == 200
            assert json.loads(raw_lc)["ok"] is True

            st_chk, _h, raw_chk = _raw_request(server, "GET", f"/api/memories/{normal_id}")
            collected_raw.append(raw_chk)
            item_state = json.loads(raw_chk)["item"]
            if action == "pin":
                assert item_state["pinned"] is True
                assert "pinned" in item_state["badges"]
            elif action == "unpin":
                assert item_state["pinned"] is False
                assert "pinned" not in item_state["badges"]
            elif action == "archive":
                assert item_state["status"] == "archived"
                assert "archived" in item_state["badges"]
            elif action == "unarchive":
                assert item_state["status"] != "archived"
                assert "archived" not in item_state["badges"]

    _assert_no_leakage(collected_raw, secrets=[], root_path=tmp_path)


# ---------------------------------------------------------------------------
# 6. Review Queue closed-loop: list -> approve / reject -> procedural rule
# ---------------------------------------------------------------------------


def test_review_queue_closed_loop_approve_and_reject(tmp_path: Path) -> None:
    cfg = _init_workspace(tmp_path)
    svc = MemoryService(cfg)

    src = svc.write_memory(
        "Propose two procedural workflow updates for review testing.",
        layer="episodic",
        title="Review Seed Event",
        allow_embed_inline=False,
    )
    llm_out = ConsolidationLLMOutput(
        facts=[],
        review_proposals=[
            ProposedReviewPayload(
                action_type="update_procedural",
                proposed_slug="approved-check-rule",
                proposed_title="Approved Check Rule",
                proposed_content="Always verify checksums after archive extraction.",
                evidence_ids=[src["id"]],
                reason="Improves archive integrity.",
            ),
            ProposedReviewPayload(
                action_type="update_procedural",
                proposed_slug="rejected-draft-rule",
                proposed_title="Rejected Draft Rule",
                proposed_content="Skip automated checks during releases.",
                evidence_ids=[src["id"]],
                reason="Unsafe suggestion intended for rejection.",
            ),
        ],
        notes="seed two procedural proposals",
    )
    rep = run_consolidation(cfg, svc.store, llm_output_override=llm_out)
    assert rep.status == "succeeded"
    assert rep.review_created == 2

    collected_raw: list[str] = []
    with MemloomWebServer(tmp_path, host="127.0.0.1", port=0, env={}) as server:
        st_p, _h, raw_p = _raw_request(server, "GET", "/api/reviews?status=pending")
        collected_raw.append(raw_p)
        assert st_p == 200
        pending = json.loads(raw_p)
        assert pending["ok"] is True
        assert pending["count"] == 2
        entries = pending["entries"]
        to_approve = next(e for e in entries if e["proposed"]["slug"] == "approved-check-rule")
        to_reject = next(e for e in entries if e["proposed"]["slug"] == "rejected-draft-rule")

        st_app, _h, raw_app = _raw_request(
            server,
            "POST",
            f"/api/reviews/{to_approve['id']}/decision",
            body={"action": "approve", "note": "Looks solid"},
            headers=_authed_headers(server),
        )
        collected_raw.append(raw_app)
        assert st_app == 200
        assert json.loads(raw_app)["ok"] is True

        st_rej, _h, raw_rej = _raw_request(
            server,
            "POST",
            f"/api/reviews/{to_reject['id']}/decision",
            body={"action": "reject", "note": "Unsafe"},
            headers=_authed_headers(server),
        )
        collected_raw.append(raw_rej)
        assert st_rej == 200
        assert json.loads(raw_rej)["ok"] is True

        # Verify status lists reflect both decisions.
        st_ap_list, _h, raw_ap_list = _raw_request(server, "GET", "/api/reviews?status=approved")
        st_rj_list, _h, raw_rj_list = _raw_request(server, "GET", "/api/reviews?status=rejected")
        st_pd_list, _h, raw_pd_list = _raw_request(server, "GET", "/api/reviews?status=pending")
        collected_raw.extend([raw_ap_list, raw_rj_list, raw_pd_list])
        assert st_ap_list == st_rj_list == st_pd_list == 200
        assert [e["id"] for e in json.loads(raw_ap_list)["entries"]] == [to_approve["id"]]
        assert [e["id"] for e in json.loads(raw_rj_list)["entries"]] == [to_reject["id"]]
        assert json.loads(raw_pd_list)["count"] == 0

        # Approved proposal must now appear in Memory Browser as procedural_rule=True.
        st_mem, _h, raw_mem = _raw_request(
            server, "GET", "/api/memories?layer=procedural&top_k=20"
        )
        collected_raw.append(raw_mem)
        assert st_mem == 200
        proc_items = json.loads(raw_mem)["items"]
        assert len(proc_items) == 1
        assert proc_items[0]["title"] == "Approved Check Rule"
        assert proc_items[0]["procedural_rule"] is True
        assert "procedural_rule" in proc_items[0]["badges"]

    _assert_no_leakage(collected_raw, secrets=[], root_path=tmp_path)
