"""Offline adversarial resilience tests for consolidation, adaptive batching, and circuit breaker."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from openai import APIConnectionError, APIStatusError

try:
    import httpx
except ImportError:  # pragma: no cover - optional runtime check
    httpx = None  # type: ignore[assignment]

from agent_memory.config import load_config
from agent_memory.consolidator import (
    ConsolidationCallError,
    _call_consolidator_llm,
    compute_shrunk_batch_limit,
    run_consolidation,
)
from agent_memory.locking import acquire_vault_lock
from agent_memory.service import MemoryService
from agent_memory.tick import (
    get_tick_health_alert,
    get_tick_state_summary,
    reset_tick_circuit,
    run_tick,
)
from agent_memory.vault_io import load_vault_state

_TEST_URL = "https://example.invalid/v1/chat/completions"
_SYNTHETIC_SECRET = "sk-secret-provider-leak-1234567890"


class _CompletionStub:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if callable(response):
            return response(**kwargs)
        if isinstance(response, Exception):
            raise response
        return response


def _response(content: str) -> object:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _make_api_status_error(status_code: int, message: str) -> APIStatusError:
    if httpx is not None:
        req = httpx.Request("POST", _TEST_URL)
        resp = httpx.Response(status_code, request=req, text=message)
        return APIStatusError(message, response=resp, body={"error": {"message": message}})
    resp_stub = SimpleNamespace(status_code=status_code, headers={}, text=message)
    req_stub = SimpleNamespace(method="POST", url=_TEST_URL)
    exc = APIStatusError.__new__(APIStatusError)
    Exception.__init__(exc, message)
    exc.status_code = status_code  # type: ignore[misc]
    exc.response = resp_stub  # type: ignore[assignment]
    exc.request = req_stub  # type: ignore[assignment]
    exc.body = {"error": {"message": message}}
    return exc


def _make_status_stub_error(status_code: int, message: str) -> Exception:
    class _StatusStubError(RuntimeError):
        def __init__(self) -> None:
            super().__init__(message)
            self.status_code = status_code

    return _StatusStubError()


def _make_api_connection_error(message: str = "upstream socket reset") -> APIConnectionError:
    if httpx is not None:
        req = httpx.Request("POST", _TEST_URL)
        return APIConnectionError(message=message, request=req)
    req_stub = SimpleNamespace(method="POST", url=_TEST_URL, headers={})
    return APIConnectionError(message=message, request=req_stub)  # type: ignore[arg-type]


def _make_resilience_cfg(
    tmp_path: Path,
    *,
    batch_limit: int = 8,
    min_batch_limit: int = 1,
    batch_shrink_factor: float = 0.5,
    adaptive_batch_shrink: bool = True,
    max_consecutive_failures: int = 4,
    circuit_half_open_after_minutes: float = 0.0,
):
    cfg = load_config(tmp_path, load_dotenv_file=False)
    return replace(
        cfg,
        fallback_embed=replace(cfg.fallback_embed, enabled=False),
        consolidator=replace(
            cfg.consolidator,
            batch_limit=batch_limit,
            min_batch_limit=min_batch_limit,
            batch_shrink_factor=batch_shrink_factor,
            adaptive_batch_shrink=adaptive_batch_shrink,
        ),
        triggers=replace(
            cfg.triggers,
            backlog_threshold=1,
            retry_backoff_base_minutes=30.0,
            retry_backoff_max_minutes=360.0,
            max_consecutive_failures=max_consecutive_failures,
            circuit_half_open_after_minutes=circuit_half_open_after_minutes,
        ),
        vault_git=replace(cfg.vault_git, auto_commit=False),
    )


class _TickServiceStub:
    def __init__(self, outcomes: list[object] | None = None) -> None:
        self.status_result = SimpleNamespace(
            pending_embed_by_role={},
            inbox_pending_count=10,
            oldest_pending_age_hours=0.0,
        )
        self.outcomes: list[object] = list(outcomes or [])
        self.calls: list[dict[str, Any]] = []

    def status(self) -> object:
        return self.status_result

    def consolidate(self, **kwargs: Any) -> object:
        self.calls.append(dict(kwargs))
        if not self.outcomes:
            return SimpleNamespace(status="succeeded", warnings=[], error=None, items_in=1)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def drain_embeddings(self, *, respect_power: bool = True) -> object:
        return SimpleNamespace(primary_embedded=0, fallback_embedded=0, warnings=[])


def _patch_tick_service(monkeypatch: pytest.MonkeyPatch, service: _TickServiceStub) -> None:
    monkeypatch.setenv("MEMORY_CONSOLIDATE_API_KEY", "test-only-key")
    monkeypatch.setattr("agent_memory.tick.MemoryService", lambda cfg: service)


def _read_tick_state(cfg: Any) -> dict[str, Any]:
    return json.loads((cfg.paths.cache_dir / "tick_state.json").read_text(encoding="utf-8"))


def _write_tick_state(cfg: Any, state: dict[str, Any]) -> None:
    cfg.paths.cache_dir.mkdir(parents=True, exist_ok=True)
    (cfg.paths.cache_dir / "tick_state.json").write_text(json.dumps(state), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Batch shrinking math & config validation
# ---------------------------------------------------------------------------


def test_compute_shrunk_batch_limit_progressions() -> None:
    # Standard halving progression: 8 -> 4 -> 2 -> 1 -> 1
    assert compute_shrunk_batch_limit(8) == 4
    assert compute_shrunk_batch_limit(4) == 2
    assert compute_shrunk_batch_limit(2) == 1
    assert compute_shrunk_batch_limit(1) == 1

    # Odd values: 5 -> 2 -> 1
    assert compute_shrunk_batch_limit(5) == 2
    assert compute_shrunk_batch_limit(2) == 1

    # Custom floor min_batch_limit=2
    assert compute_shrunk_batch_limit(8, min_batch_limit=2) == 4
    assert compute_shrunk_batch_limit(3, min_batch_limit=2) == 2
    assert compute_shrunk_batch_limit(2, min_batch_limit=2) == 2
    assert compute_shrunk_batch_limit(1, min_batch_limit=2) == 2

    # Custom shrink_factor
    assert compute_shrunk_batch_limit(10, min_batch_limit=1, shrink_factor=0.7) == 7
    assert compute_shrunk_batch_limit(7, min_batch_limit=1, shrink_factor=0.7) == 4
    assert compute_shrunk_batch_limit(2, min_batch_limit=1, shrink_factor=0.99) == 1


@pytest.mark.parametrize(
    "toml_body,match",
    [
        (
            "[consolidator]\nbatch_limit = 4\nmin_batch_limit = 5\n",
            "min_batch_limit",
        ),
        (
            "[consolidator]\nbatch_shrink_factor = 0.0\n",
            "batch_shrink_factor",
        ),
        (
            "[consolidator]\nbatch_shrink_factor = -0.25\n",
            "batch_shrink_factor",
        ),
        (
            "[consolidator]\nbatch_shrink_factor = 1.0\n",
            "batch_shrink_factor",
        ),
        (
            "[consolidator]\nbatch_shrink_factor = 1.5\n",
            "batch_shrink_factor",
        ),
        (
            "[triggers]\ncircuit_half_open_after_minutes = -1.0\n",
            "circuit_half_open_after_minutes",
        ),
    ],
)
def test_load_config_rejects_invalid_resilience_bounds(
    tmp_path: Path, toml_body: str, match: str
) -> None:
    (tmp_path / "config.toml").write_text(toml_body, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_config(tmp_path, load_dotenv_file=False)


def test_load_config_preserves_backward_compatible_defaults(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        "[consolidator]\nbatch_limit = 8\n[triggers]\nbacklog_threshold = 20\n",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path, load_dotenv_file=False)

    assert cfg.consolidator.min_batch_limit == 1
    assert cfg.consolidator.adaptive_batch_shrink is True
    assert cfg.consolidator.batch_shrink_factor == 0.5
    assert cfg.triggers.circuit_half_open_after_minutes == 0.0
    assert cfg.triggers.retry_backoff_base_minutes == 30.0
    assert cfg.triggers.retry_backoff_max_minutes == 360.0
    assert cfg.triggers.max_consecutive_failures == 4


# ---------------------------------------------------------------------------
# 2. _call_consolidator_llm offline adversarial cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factory", [_make_api_status_error, _make_status_stub_error])
def test_call_llm_http_524_fails_single_attempt_and_recommends_shrink(
    tmp_path: Path, factory: Any
) -> None:
    cfg = _make_resilience_cfg(tmp_path, batch_limit=8)
    client = _CompletionStub(
        [
            factory(524, "origin read timeout"),
            _response('{"facts":[],"review_proposals":[],"notes":""}'),
        ]
    )

    with pytest.raises(ConsolidationCallError) as exc_info:
        _call_consolidator_llm(cfg, "system", "user", client=client, batch_size=8)  # type: ignore[arg-type]

    exc = exc_info.value
    assert isinstance(exc, RuntimeError)
    assert exc.failure_kind == "http_524"
    assert exc.http_status == 524
    assert exc.attempts == 1
    assert exc.retried is False
    assert len(client.calls) == 1
    assert "not retried" in str(exc).lower()
    assert exc.should_shrink_batch is True
    assert exc.recommended_next_batch_limit == 4


@pytest.mark.parametrize(
    "status_code,expected_kind",
    [
        (504, "timeout"),
        (408, "timeout"),
        (502, "http_5xx"),
        (503, "http_5xx"),
    ],
)
def test_call_llm_timeout_and_5xx_single_attempt_shrink(
    tmp_path: Path, status_code: int, expected_kind: str
) -> None:
    cfg = _make_resilience_cfg(tmp_path, batch_limit=8)
    client = _CompletionStub([_make_api_status_error(status_code, f"upstream {status_code}")])

    with pytest.raises(ConsolidationCallError) as exc_info:
        _call_consolidator_llm(cfg, "system", "user", client=client, batch_size=8)  # type: ignore[arg-type]

    exc = exc_info.value
    assert len(client.calls) == 1
    assert exc.attempts == 1
    assert exc.failure_kind == expected_kind
    assert exc.http_status == status_code
    assert exc.should_shrink_batch is True
    assert exc.recommended_next_batch_limit == 4


@pytest.mark.parametrize(
    "status_code,expected_kind",
    [
        (401, "auth"),
        (403, "auth"),
        (429, "rate_limit"),
    ],
)
def test_call_llm_auth_and_rate_limit_single_attempt_no_shrink(
    tmp_path: Path, status_code: int, expected_kind: str
) -> None:
    cfg = _make_resilience_cfg(tmp_path, batch_limit=8)
    client = _CompletionStub([_make_api_status_error(status_code, f"status {status_code}")])

    with pytest.raises(ConsolidationCallError) as exc_info:
        _call_consolidator_llm(cfg, "system", "user", client=client, batch_size=8)  # type: ignore[arg-type]

    exc = exc_info.value
    assert len(client.calls) == 1
    assert exc.attempts == 1
    assert exc.failure_kind == expected_kind
    assert exc.http_status == status_code
    assert exc.should_shrink_batch is False
    assert exc.recommended_next_batch_limit is None


def test_call_llm_connection_errors_single_attempt_and_shrink(tmp_path: Path) -> None:
    cfg = _make_resilience_cfg(tmp_path, batch_limit=8)
    errors: list[Exception] = [_make_api_connection_error("connection dropped")]
    if httpx is not None:
        req = httpx.Request("POST", _TEST_URL)
        errors.append(httpx.TransportError("transport closed", request=req))

    for err in errors:
        client = _CompletionStub([err])
        with pytest.raises(ConsolidationCallError) as exc_info:
            _call_consolidator_llm(cfg, "system", "user", client=client, batch_size=8)  # type: ignore[arg-type]
        exc = exc_info.value
        assert len(client.calls) == 1
        assert exc.attempts == 1
        assert exc.failure_kind == "connection"
        assert exc.should_shrink_batch is True
        assert exc.recommended_next_batch_limit == 4


def test_call_llm_truncated_json_retries_and_succeeds(tmp_path: Path) -> None:
    cfg = _make_resilience_cfg(tmp_path, batch_limit=8)
    truncated = '{"facts": [{"topic_slug": "a"'
    repaired = json.dumps({"facts": [], "review_proposals": [], "notes": "recovered"})
    client = _CompletionStub([_response(truncated), _response(repaired)])

    out = _call_consolidator_llm(cfg, "system", "user", client=client, batch_size=8)  # type: ignore[arg-type]

    assert out.notes == "recovered"
    assert len(client.calls) == 2
    assert client.calls[0]["response_format"]["type"] == "json_schema"
    assert client.calls[1]["response_format"] == {"type": "json_object"}
    retry_messages = client.calls[1]["messages"]
    assert len(retry_messages) == 3
    assert "truncated" in retry_messages[2]["content"].lower() or "valid json" in retry_messages[2]["content"].lower()


def test_call_llm_truncated_json_exhausts_retries_and_shrinks(tmp_path: Path) -> None:
    cfg = _make_resilience_cfg(tmp_path, batch_limit=8)
    truncated = '{"facts": [{"topic_slug": "a"'
    client = _CompletionStub([_response(truncated), _response(truncated)])

    with pytest.raises(ConsolidationCallError) as exc_info:
        _call_consolidator_llm(cfg, "system", "user", client=client, batch_size=8)  # type: ignore[arg-type]

    exc = exc_info.value
    assert len(client.calls) == 2
    assert exc.failure_kind == "json_parse"
    assert exc.attempts == 2
    assert exc.retried is True
    assert exc.should_shrink_batch is True
    assert exc.recommended_next_batch_limit == 4


def test_call_llm_validation_error_repairs_on_retry(tmp_path: Path) -> None:
    cfg = _make_resilience_cfg(tmp_path, batch_limit=8)
    invalid_payload = json.dumps(
        {
            "facts": [
                {
                    "topic_slug": "ops",
                    "title": "Retry repair",
                    "claim": "Always validate payloads.",
                    "confidence": 0.9,
                }
            ],
            "review_proposals": [],
            "notes": "",
        }
    )
    valid_payload = json.dumps(
        {
            "facts": [
                {
                    "topic_slug": "ops",
                    "title": "Retry repair",
                    "claim": "Always validate payloads.",
                    "l0_summary": "Validate payloads",
                    "source_ids": ["evt_001"],
                    "confidence": 0.9,
                }
            ],
            "review_proposals": [],
            "notes": "fixed",
        }
    )
    client = _CompletionStub([_response(invalid_payload), _response(valid_payload)])

    out = _call_consolidator_llm(cfg, "system", "user", client=client, batch_size=8)  # type: ignore[arg-type]

    assert len(out.facts) == 1
    assert len(client.calls) == 2
    feedback = client.calls[1]["messages"][2]["content"]
    assert "facts.0.l0_summary" in feedback
    assert "facts.0.source_ids" in feedback


def test_call_llm_validation_error_exhausted_reports_missing_and_extra_fields(
    tmp_path: Path,
) -> None:
    cfg = _make_resilience_cfg(tmp_path, batch_limit=8)
    missing_fields_payload = json.dumps(
        {
            "facts": [
                {
                    "topic_slug": "ops",
                    "title": "Missing required fields",
                    "claim": "Claim without summary or sources.",
                    "confidence": 0.85,
                }
            ],
            "review_proposals": [],
            "notes": "",
        }
    )
    client = _CompletionStub([_response(missing_fields_payload), _response(missing_fields_payload)])

    with pytest.raises(ConsolidationCallError) as exc_info:
        _call_consolidator_llm(cfg, "system", "user", client=client, batch_size=8)  # type: ignore[arg-type]

    exc = exc_info.value
    assert len(client.calls) == 2
    assert exc.failure_kind == "validation"
    assert exc.attempts == 2
    assert exc.retried is True
    assert exc.should_shrink_batch is True
    assert "facts.0.l0_summary" in exc.missing_fields
    assert "facts.0.source_ids" in exc.missing_fields
    assert len(exc.validation_errors) >= 2

    extra_payload = json.dumps(
        {
            "facts": [],
            "review_proposals": [],
            "notes": "",
            "unexpected_key": "disallowed",
        }
    )
    extra_client = _CompletionStub([_response(extra_payload), _response(extra_payload)])
    with pytest.raises(ConsolidationCallError) as extra_exc_info:
        _call_consolidator_llm(cfg, "system", "user", client=extra_client, batch_size=8)  # type: ignore[arg-type]
    extra_exc = extra_exc_info.value
    assert extra_exc.failure_kind == "validation"
    assert extra_exc.should_shrink_batch is True
    assert any(err["loc"] == "unexpected_key" for err in extra_exc.validation_errors)


def test_call_llm_redacts_upstream_secrets(tmp_path: Path) -> None:
    cfg = _make_resilience_cfg(tmp_path, batch_limit=8)
    leaked_msg = f"upstream auth failed for token {_SYNTHETIC_SECRET}"
    client = _CompletionStub([_make_api_status_error(524, leaked_msg)])

    with pytest.raises(ConsolidationCallError) as exc_info:
        _call_consolidator_llm(cfg, "system", "user", client=client, batch_size=8)  # type: ignore[arg-type]

    exc = exc_info.value
    diag = exc.to_diagnostic_dict()
    assert _SYNTHETIC_SECRET not in str(exc)
    assert _SYNTHETIC_SECRET not in json.dumps(diag)
    assert "REDACTED" in str(exc) or "[REDACTED" in diag["provider_message"]


# ---------------------------------------------------------------------------
# 3. 3-phase concurrency & lock contract under failure
# ---------------------------------------------------------------------------


def test_run_consolidation_releases_vault_lock_during_phase2_and_preserves_raw_on_524(
    tmp_path: Path,
) -> None:
    cfg = _make_resilience_cfg(tmp_path, batch_limit=8)
    svc = MemoryService(cfg)
    seeded_ids: list[str] = []
    for idx in range(3):
        rec = svc.write_memory(
            f"Raw observation number {idx}",
            layer="episodic",
            title=f"Event {idx}",
            allow_embed_inline=False,
        )
        seeded_ids.append(rec["id"])

    lock_acquired_in_phase2 = False

    def _phase2_fail(**kwargs: Any) -> object:
        nonlocal lock_acquired_in_phase2
        with acquire_vault_lock(cfg.paths.locks_dir, timeout_s=0.1):
            lock_acquired_in_phase2 = True
        raise _make_api_status_error(524, "proxy read timeout in phase 2")

    client = _CompletionStub([_phase2_fail])

    with pytest.raises(ConsolidationCallError) as exc_info:
        run_consolidation(cfg, svc.store, llm_client=client)  # type: ignore[arg-type]

    assert lock_acquired_in_phase2 is True
    exc = exc_info.value
    assert exc.failure_kind == "http_524"
    assert exc.http_status == 524
    assert exc.batch_size == 3
    assert exc.recommended_next_batch_limit == 1
    assert len(client.calls) == 1

    # Vault remains intact with all raw events unsettled and zero facts/settlements written.
    snap = load_vault_state(cfg)
    assert len(snap.facts) == 0
    for ev_id in seeded_ids:
        assert ev_id in snap.events
        assert snap.events[ev_id][2] == "raw"

    status = svc.status()
    assert status.inbox_pending_count == 3


# ---------------------------------------------------------------------------
# 4. run_tick adaptive batch shrinking, diagnostics, circuit breaker
# ---------------------------------------------------------------------------


def test_run_tick_adaptive_shrink_and_step_up_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_resilience_cfg(
        tmp_path,
        batch_limit=8,
        min_batch_limit=1,
        max_consecutive_failures=4,
    )
    err_524 = ConsolidationCallError(
        "HTTP 524 upstream timeout",
        failure_kind="http_524",
        http_status=524,
        attempts=1,
        should_shrink_batch=True,
        recommended_next_batch_limit=4,
    )
    service = _TickServiceStub(
        outcomes=[
            err_524,
            err_524,
            SimpleNamespace(status="succeeded", warnings=[], error=None, items_in=2),
            SimpleNamespace(status="succeeded", warnings=[], error=None, items_in=4),
        ]
    )
    _patch_tick_service(monkeypatch, service)

    # Failure 1 at limit=8 -> shrinks to 4
    r1 = run_tick(cfg, force=True)
    assert r1.consolidation_status == "failed"
    assert r1.failure_kind == "http_524"
    assert service.calls[0]["limit"] == 8
    s1 = _read_tick_state(cfg)
    assert s1["effective_batch_limit"] == 4
    assert s1["last_failure_kind"] == "http_524"
    assert s1["last_http_status"] == 524
    assert s1["circuit_open"] is False
    assert s1["circuit_state"] == "closed"

    # Failure 2 at limit=4 -> shrinks to 2
    r2 = run_tick(cfg, force=True)
    assert r2.consolidation_status == "failed"
    assert service.calls[1]["limit"] == 4
    s2 = _read_tick_state(cfg)
    assert s2["effective_batch_limit"] == 2
    assert s2["consecutive_failures"] == 2
    assert s2["circuit_open"] is False

    # Success at limit=2 -> resets failures and steps up 2 -> 4
    r3 = run_tick(cfg, force=True)
    assert r3.consolidation_status == "succeeded"
    assert service.calls[2]["limit"] == 2
    s3 = _read_tick_state(cfg)
    assert s3["consecutive_failures"] == 0
    assert s3["circuit_open"] is False
    assert s3["circuit_state"] == "closed"
    assert s3["last_failure_kind"] is None
    assert s3["last_http_status"] is None
    assert s3["effective_batch_limit"] == 4

    # Success at limit=4 -> restores full batch limit (None / 8)
    r4 = run_tick(cfg, force=True)
    assert r4.consolidation_status == "succeeded"
    assert service.calls[3]["limit"] == 4
    s4 = _read_tick_state(cfg)
    assert s4["effective_batch_limit"] is None
    summary = get_tick_state_summary(cfg)
    assert summary["effective_batch_limit"] == 8
    assert summary["batch_degraded"] is False


def test_run_tick_validation_failure_persists_diagnostics_across_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_resilience_cfg(tmp_path, batch_limit=8, max_consecutive_failures=4)
    val_err = ConsolidationCallError(
        "schema validation failed",
        failure_kind="validation",
        attempts=2,
        retried=True,
        batch_size=8,
        should_shrink_batch=True,
        missing_fields=["facts.0.l0_summary"],
        validation_errors=[
            {"loc": "facts.0.l0_summary", "type": "missing", "msg": "Field required"}
        ],
    )
    stub = _TickServiceStub(outcomes=[val_err])
    _patch_tick_service(monkeypatch, stub)

    res = run_tick(cfg, force=True)
    assert res.consolidation_status == "failed"
    assert res.failure_kind == "validation"

    raw_state = _read_tick_state(cfg)
    assert raw_state["effective_batch_limit"] == 4
    assert raw_state["last_failure_diagnostic"]["failure_kind"] == "validation"
    assert raw_state["last_failure_diagnostic"]["missing_fields"] == ["facts.0.l0_summary"]

    alert = get_tick_health_alert(cfg)
    assert alert is not None
    assert alert["severity"] == "warning"
    assert alert["last_failure_kind"] == "validation"
    assert alert["effective_batch_limit"] == 4
    assert alert["last_failure_diagnostic"]["missing_fields"] == ["facts.0.l0_summary"]

    summary = get_tick_state_summary(cfg)
    assert summary["batch_degraded"] is True
    assert summary["effective_batch_limit"] == 4
    assert summary["last_failure_kind"] == "validation"
    assert summary["last_failure_diagnostic"]["missing_fields"] == ["facts.0.l0_summary"]

    real_svc = MemoryService(cfg)
    real_svc.store.initialize()
    doc = real_svc.doctor(tick_state_summary=summary)
    assert doc["status"] == "warn"
    assert doc["checks"]["tick_consolidator"]["last_failure_diagnostic"]["missing_fields"] == [
        "facts.0.l0_summary"
    ]
    assert any("last_failure_kind=validation" in w for w in doc["warnings"])


def test_run_tick_half_open_probe_failure_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_resilience_cfg(
        tmp_path,
        batch_limit=8,
        min_batch_limit=1,
        max_consecutive_failures=2,
        circuit_half_open_after_minutes=60.0,
    )
    err_524 = ConsolidationCallError(
        "HTTP 524",
        failure_kind="http_524",
        http_status=524,
        attempts=1,
        should_shrink_batch=True,
    )
    service = _TickServiceStub(
        outcomes=[
            err_524,
            err_524,
            err_524,  # Case A: half-open probe fails -> re-opens immediately
            SimpleNamespace(status="succeeded", warnings=[], error=None, items_in=1),  # Case B: succeeds
        ]
    )
    _patch_tick_service(monkeypatch, service)

    # Trip circuit to open
    run_tick(cfg, force=True)
    run_tick(cfg, force=True)
    open_state = _read_tick_state(cfg)
    assert open_state["circuit_open"] is True
    assert open_state["circuit_state"] == "open"

    # Before 60 minutes elapsed: skipped with circuit_open
    recent_fail = (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat().replace("+00:00", "Z")
    open_state["last_failure_at"] = recent_fail
    open_state["next_retry_after"] = "2000-01-01T00:00:00Z"
    _write_tick_state(cfg, open_state)
    skipped = run_tick(cfg)
    assert skipped.skipped_reason == "circuit_open"
    assert len(service.calls) == 2

    # Case A: Backdate beyond 60 min -> half-open probe runs with min_batch_limit=1 and fails -> re-opens
    old_fail = (datetime.now(timezone.utc) - timedelta(minutes=65)).isoformat().replace("+00:00", "Z")
    open_state["last_failure_at"] = old_fail
    _write_tick_state(cfg, open_state)
    probe_fail = run_tick(cfg)
    assert probe_fail.consolidation_status == "failed"
    assert service.calls[2]["limit"] == 1
    reopened = _read_tick_state(cfg)
    assert reopened["circuit_open"] is True
    assert reopened["circuit_state"] == "open"

    # Case B: Backdate beyond 60 min -> half-open probe runs with min_batch_limit=1 and succeeds -> closes
    reopened["last_failure_at"] = old_fail
    _write_tick_state(cfg, reopened)
    probe_ok = run_tick(cfg)
    assert probe_ok.consolidation_status == "succeeded"
    assert service.calls[3]["limit"] == 1
    closed = _read_tick_state(cfg)
    assert closed["circuit_open"] is False
    assert closed["circuit_state"] == "closed"
    assert closed["consecutive_failures"] == 0
    assert closed["last_failure_kind"] is None


def test_reset_tick_circuit_restores_state_and_batch_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_resilience_cfg(
        tmp_path,
        batch_limit=8,
        min_batch_limit=1,
        max_consecutive_failures=1,
    )
    err_524 = ConsolidationCallError(
        "HTTP 524",
        failure_kind="http_524",
        http_status=524,
        attempts=1,
        should_shrink_batch=True,
    )
    service = _TickServiceStub(outcomes=[err_524])
    _patch_tick_service(monkeypatch, service)

    run_tick(cfg, force=True)
    tripped = get_tick_state_summary(cfg)
    assert tripped["circuit_open"] is True
    assert tripped["circuit_state"] == "open"
    assert tripped["effective_batch_limit"] == 4
    assert tripped["batch_degraded"] is True

    reset = reset_tick_circuit(cfg, reset_batch_limit=True)
    assert reset["circuit_open"] is False
    assert reset["circuit_state"] == "closed"
    assert reset["consecutive_failures"] == 0
    assert reset["last_failure_kind"] is None
    assert reset["last_http_status"] is None
    assert reset["last_failure_diagnostic"] is None
    assert reset["effective_batch_limit"] == 8
    assert reset["batch_degraded"] is False
    assert get_tick_health_alert(cfg) is None
