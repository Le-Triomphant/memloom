"""Focused safety tests for consolidation retries, tick backoff, and diagnostics."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_memory.config import load_config
from agent_memory.consolidator import _call_consolidator_llm
from agent_memory.tick import get_tick_health_alert, run_tick


class _CompletionStub:
    def __init__(self, responses: list[object]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _response(content: str) -> object:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_timeout_fails_without_retry(tmp_path: Path) -> None:
    cfg = load_config(tmp_path, load_dotenv_file=False)
    client = _CompletionStub([TimeoutError("read timed out"), _response('{"facts":[]}')])

    with pytest.raises(RuntimeError, match="not retried"):
        _call_consolidator_llm(cfg, "system", "user", client=client)  # type: ignore[arg-type]

    assert len(client.calls) == 1


def test_parse_failure_retries_with_json_object(tmp_path: Path) -> None:
    cfg = load_config(tmp_path, load_dotenv_file=False)
    client = _CompletionStub([_response("not-json"), _response('{"facts":[],"review_proposals":[]}')])

    output = _call_consolidator_llm(cfg, "system", "user", client=client)  # type: ignore[arg-type]

    assert output.facts == []
    assert len(client.calls) == 2
    assert client.calls[0]["response_format"]["type"] == "json_schema"  # type: ignore[index]
    assert client.calls[1]["response_format"] == {"type": "json_object"}


def _tick_config(tmp_path: Path, *, max_failures: int = 4):
    cfg = load_config(tmp_path, load_dotenv_file=False)
    return replace(
        cfg,
        triggers=replace(
            cfg.triggers,
            backlog_threshold=1,
            retry_backoff_base_minutes=30.0,
            retry_backoff_max_minutes=360.0,
            max_consecutive_failures=max_failures,
        ),
    )


class _ServiceStub:
    def __init__(self, *, status: str = "failed") -> None:
        self.status_result = SimpleNamespace(
            pending_embed_by_role={},
            inbox_pending_count=1,
            oldest_pending_age_hours=0.0,
        )
        self.consolidation_status = status
        self.consolidate_calls = 0

    def status(self) -> object:
        return self.status_result

    def consolidate(self, **kwargs: object) -> object:
        self.consolidate_calls += 1
        if self.consolidation_status == "raise":
            raise TimeoutError("mock consolidation timeout")
        return SimpleNamespace(status=self.consolidation_status, warnings=[], error=None)

    def drain_embeddings(self, *, respect_power: bool = True) -> object:
        return SimpleNamespace(primary_embedded=0, fallback_embedded=0, warnings=[])


def _patch_service(monkeypatch: pytest.MonkeyPatch, service: _ServiceStub) -> None:
    monkeypatch.setenv("MEMORY_CONSOLIDATE_API_KEY", "test-only-key")
    monkeypatch.setattr("agent_memory.tick.MemoryService", lambda cfg: service)


def _read_state(cfg: object) -> dict[str, object]:
    return json.loads((cfg.paths.cache_dir / "tick_state.json").read_text(encoding="utf-8"))  # type: ignore[attr-defined]


def _read_log(cfg: object) -> list[dict[str, object]]:
    path = cfg.paths.logs_dir / "tick.log"  # type: ignore[attr-defined]
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_failure_sets_backoff_and_next_tick_skips_consolidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _tick_config(tmp_path)
    service = _ServiceStub(status="raise")
    _patch_service(monkeypatch, service)

    first = run_tick(cfg)
    second = run_tick(cfg)

    assert first.consolidation_status == "failed"
    assert second.consolidation_status == "backoff_cooldown"
    assert second.skipped_reason == "backoff_cooldown"
    assert service.consolidate_calls == 1
    state = _read_state(cfg)
    assert state["consecutive_failures"] == 1
    assert state["circuit_open"] is False
    assert state["next_retry_after"]

    entries = _read_log(cfg)
    assert len(entries) == 2
    assert entries[0]["consolidation_status"] == "failed"
    assert entries[0]["error"]
    assert entries[1]["skipped_reason"] == "backoff_cooldown"
    assert entries[1]["consolidation_status"] == "backoff_cooldown"


def test_exponential_backoff_circuit_breaker_and_force_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _tick_config(tmp_path, max_failures=2)
    service = _ServiceStub(status="raise")
    _patch_service(monkeypatch, service)

    run_tick(cfg, force=True)
    state1 = _read_state(cfg)
    run_tick(cfg, force=True)
    state2 = _read_state(cfg)

    retry1 = datetime.fromisoformat(str(state1["next_retry_after"]).replace("Z", "+00:00"))
    fail1 = datetime.fromisoformat(str(state1["last_failure_at"]).replace("Z", "+00:00"))
    retry2 = datetime.fromisoformat(str(state2["next_retry_after"]).replace("Z", "+00:00"))
    fail2 = datetime.fromisoformat(str(state2["last_failure_at"]).replace("Z", "+00:00"))
    assert 29.9 * 60 <= (retry1 - fail1).total_seconds() <= 30.1 * 60
    assert 59.9 * 60 <= (retry2 - fail2).total_seconds() <= 60.1 * 60
    assert state2["consecutive_failures"] == 2
    assert state2["circuit_open"] is True

    state2["next_retry_after"] = "2000-01-01T00:00:00Z"
    (cfg.paths.cache_dir / "tick_state.json").write_text(json.dumps(state2), encoding="utf-8")
    skipped = run_tick(cfg)
    assert skipped.skipped_reason == "circuit_open"
    assert skipped.consolidation_status == "circuit_open"
    assert service.consolidate_calls == 2

    service.consolidation_status = "succeeded"
    forced = run_tick(cfg, force=True)
    assert forced.consolidation_status == "succeeded"
    reset = _read_state(cfg)
    assert reset["consecutive_failures"] == 0
    assert reset["circuit_open"] is False
    assert reset["next_retry_after"] is None
    assert reset["last_success_at"]


def test_load_config_defaults_when_new_trigger_keys_are_absent(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        "[triggers]\nbacklog_threshold = 20\n",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path, load_dotenv_file=False)

    assert cfg.triggers.retry_backoff_base_minutes == 30.0
    assert cfg.triggers.retry_backoff_max_minutes == 360.0
    assert cfg.triggers.max_consecutive_failures == 4


def test_corrupt_tick_state_is_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _tick_config(tmp_path)
    cfg.paths.cache_dir.mkdir(parents=True, exist_ok=True)
    (cfg.paths.cache_dir / "tick_state.json").write_text("{broken", encoding="utf-8")
    service = _ServiceStub(status="succeeded")
    _patch_service(monkeypatch, service)

    result = run_tick(cfg)

    assert result.consolidation_status == "succeeded"
    assert _read_state(cfg)["consecutive_failures"] == 0


def test_health_alert_surfaces_failure_and_circuit_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _tick_config(tmp_path, max_failures=2)
    assert get_tick_health_alert(cfg) is None

    service = _ServiceStub(status="raise")
    _patch_service(monkeypatch, service)

    run_tick(cfg, force=True)
    warn = get_tick_health_alert(cfg)
    assert warn is not None
    assert warn["severity"] == "warning"
    assert warn["consecutive_failures"] == 1
    assert warn["circuit_open"] is False

    run_tick(cfg, force=True)
    crit = get_tick_health_alert(cfg)
    assert crit is not None
    assert crit["severity"] == "critical"
    assert crit["circuit_open"] is True
    assert "tick.log" in str(crit["log_path"])

    service.consolidation_status = "succeeded"
    run_tick(cfg, force=True)
    assert get_tick_health_alert(cfg) is None
