"""Short-lived background maintenance runner (`agent-memory tick`) with single-instance lock."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent_memory.config import AppConfig, load_config
from agent_memory.consolidator import ConsolidationCallError, compute_shrunk_batch_limit
from agent_memory.locking import LockTimeoutError, acquire_tick_lock
from agent_memory.power import get_power_state
from agent_memory.schema import TriggerReason
from agent_memory.service import MemoryService

_TICK_STATE_NAME = "tick_state.json"
_TICK_LOG_NAME = "tick.log"
_TICK_LOG_MAX_BYTES = 2 * 1024 * 1024


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _empty_tick_state() -> dict[str, Any]:
    return {
        "consecutive_failures": 0,
        "last_failure_at": None,
        "next_retry_after": None,
        "last_error": None,
        "last_status": None,
        "last_success_at": None,
        "circuit_open": False,
        "circuit_state": "closed",
        "effective_batch_limit": None,
        "last_failure_kind": None,
        "last_http_status": None,
        "last_failure_diagnostic": None,
    }


def _read_tick_state(cfg: AppConfig) -> dict[str, Any]:
    state = _empty_tick_state()
    try:
        with (cfg.paths.cache_dir / _TICK_STATE_NAME).open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            return state
        for key in state:
            if key in loaded:
                state[key] = loaded[key]
        if not isinstance(state["consecutive_failures"], int) or state["consecutive_failures"] < 0:
            return _empty_tick_state()
        state["circuit_open"] = bool(state["circuit_open"])
        if state["circuit_state"] not in {"closed", "half_open", "open"}:
            state["circuit_state"] = "open" if state["circuit_open"] else "closed"
        elif state["circuit_open"] and state["circuit_state"] == "closed":
            state["circuit_state"] = "open"
        elif not state["circuit_open"] and state["circuit_state"] == "open":
            state["circuit_state"] = "closed"
        eff = state["effective_batch_limit"]
        if eff is not None and (not isinstance(eff, int) or isinstance(eff, bool) or eff < 1):
            state["effective_batch_limit"] = None
        if state["last_http_status"] is not None and (
            not isinstance(state["last_http_status"], int)
            or isinstance(state["last_http_status"], bool)
        ):
            state["last_http_status"] = None
        if state["last_failure_diagnostic"] is not None and not isinstance(
            state["last_failure_diagnostic"], dict
        ):
            state["last_failure_diagnostic"] = None
        return state
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        return state


def _write_tick_state(cfg: AppConfig, state: dict[str, Any]) -> None:
    path = cfg.paths.cache_dir / _TICK_STATE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(state, fh, ensure_ascii=False, separators=(",", ":"))
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_path, path)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _append_tick_log(cfg: AppConfig, result: TickResult) -> None:
    path = cfg.paths.logs_dir / _TICK_LOG_NAME
    entry = {
        "timestamp": _iso_utc(_utc_now()),
        "ran": result.ran,
        "skipped_reason": result.skipped_reason,
        "trigger_reason": result.trigger_reason,
        "consolidation_status": result.consolidation_status,
        "maintenance_status": result.maintenance_status,
        "maintenance_actions": result.maintenance_actions,
        "primary_embedded": result.primary_embedded,
        "fallback_embedded": result.fallback_embedded,
        "effective_batch_limit": result.effective_batch_limit,
        "failure_kind": result.failure_kind,
        "warnings": result.warnings,
        "error": result.error,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
        if path.exists() and path.stat().st_size > _TICK_LOG_MAX_BYTES:
            os.replace(path, path.with_name(f"{path.name}.1"))
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
    except OSError:
        # Maintenance should remain best-effort if the log volume is unavailable.
        return


@dataclass
class TickResult:
    ran: bool = False
    skipped_reason: str | None = None
    trigger_reason: str | None = None
    primary_embedded: int = 0
    fallback_embedded: int = 0
    consolidation_status: str | None = None
    effective_batch_limit: int | None = None
    failure_kind: str | None = None
    maintenance_status: str | None = None
    maintenance_actions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def evaluate_consolidation_trigger(cfg: AppConfig, service: MemoryService) -> TriggerReason | None:
    snap = service.status()
    if snap.inbox_pending_count <= 0:
        return None
    if snap.inbox_pending_count >= cfg.triggers.backlog_threshold:
        return "backlog"
    if (
        snap.oldest_pending_age_hours is not None
        and snap.oldest_pending_age_hours >= cfg.triggers.max_age_hours
    ):
        return "max_age"
    pstate = get_power_state()
    if (
        pstate.on_ac is True
        and pstate.session_interactive
        and pstate.idle_seconds is not None
        and pstate.idle_seconds >= cfg.triggers.idle_ac_minutes * 60.0
    ):
        return "idle_ac"
    return None


def run_tick(cfg: AppConfig, *, force: bool = False) -> TickResult:
    """Fast-exit maintenance tick: drains pending embeddings and triggers sleep consolidation when due."""
    try:
        with acquire_tick_lock(cfg.paths.locks_dir, timeout_s=0.0):
            service = MemoryService(cfg)
            snap = service.status()
            total_pending_embed = sum(snap.pending_embed_by_role.values())
            cons_trigger = "manual" if force else evaluate_consolidation_trigger(cfg, service)

            state = _read_tick_state(cfg)
            now = _utc_now()
            in_backoff = False
            if not force and cons_trigger is not None:
                retry_after = state.get("next_retry_after")
                if isinstance(retry_after, str):
                    try:
                        retry_time = datetime.fromisoformat(retry_after.replace("Z", "+00:00"))
                        in_backoff = now < retry_time
                    except ValueError:
                        in_backoff = False

            maint_due = callable(getattr(service, "is_maintenance_due", None)) and bool(
                service.is_maintenance_due(now=now)
            )

            if total_pending_embed == 0 and cons_trigger is None:
                if maint_due and callable(getattr(service, "maintain", None)):
                    try:
                        mrep = service.maintain(
                            dry_run=False,
                            force=False,
                            respect_power=True,
                            non_blocking_lock=True,
                            now=now,
                        )
                        if mrep.actions_taken:
                            result = TickResult(
                                ran=True,
                                trigger_reason="maintenance",
                                maintenance_status=mrep.status,
                                maintenance_actions=list(mrep.actions_taken),
                                warnings=list(mrep.warnings),
                            )
                        else:
                            result = TickResult(
                                ran=False,
                                skipped_reason="no_work",
                                maintenance_status=mrep.status,
                                maintenance_actions=[],
                                warnings=list(mrep.warnings),
                            )
                    except Exception as exc:
                        result = TickResult(
                            ran=False,
                            skipped_reason="no_work",
                            maintenance_status="failed",
                            warnings=[f"Low-frequency maintenance failed: {type(exc).__name__}: {exc}"],
                        )
                else:
                    result = TickResult(ran=False, skipped_reason="no_work")
                _append_tick_log(cfg, result)
                return result

            result = TickResult(ran=True, trigger_reason=cons_trigger)

            if total_pending_embed > 0:
                drain = service.drain_embeddings(respect_power=not force)
                result.primary_embedded = drain.primary_embedded
                result.fallback_embedded = drain.fallback_embedded
                result.warnings.extend(drain.warnings)

            half_open_probe = False
            if cons_trigger is not None and not force and state.get("circuit_open"):
                half_open_after = cfg.triggers.circuit_half_open_after_minutes
                last_fail_raw = state.get("last_failure_at")
                if half_open_after > 0.0 and isinstance(last_fail_raw, str):
                    try:
                        last_fail_dt = datetime.fromisoformat(last_fail_raw.replace("Z", "+00:00"))
                        if now >= last_fail_dt + timedelta(minutes=half_open_after):
                            half_open_probe = True
                    except ValueError:
                        half_open_probe = False

            if cons_trigger is not None and not force and state.get("circuit_open") and not half_open_probe:
                result.skipped_reason = "circuit_open"
                result.consolidation_status = "circuit_open"
            elif cons_trigger is not None and not force and in_backoff and not half_open_probe:
                result.skipped_reason = "backoff_cooldown"
                result.consolidation_status = "backoff_cooldown"
            elif cons_trigger is not None:
                if cfg.consolidator.get_api_key():
                    configured_limit = cfg.consolidator.batch_limit
                    min_limit = cfg.consolidator.min_batch_limit
                    stored_eff = state.get("effective_batch_limit")
                    if half_open_probe:
                        active_limit = min_limit
                        state["circuit_state"] = "half_open"
                    elif (
                        cfg.consolidator.adaptive_batch_shrink
                        and isinstance(stored_eff, int)
                        and min_limit <= stored_eff < configured_limit
                    ):
                        active_limit = stored_eff
                    else:
                        active_limit = configured_limit
                    result.effective_batch_limit = active_limit
                    try:
                        crep = service.consolidate(
                            dry_run=False,
                            trigger_reason=cons_trigger,
                            limit=active_limit,
                        )
                        result.consolidation_status = crep.status
                        result.warnings.extend(crep.warnings)
                        state["last_status"] = crep.status
                        if crep.status in {"succeeded", "noop"}:
                            next_eff = _recover_batch_limit(
                                cfg,
                                stored_eff if isinstance(stored_eff, int) else None,
                                had_items=(crep.status == "succeeded" and getattr(crep, "items_in", 1) > 0),
                            )
                            state.update(
                                consecutive_failures=0,
                                next_retry_after=None,
                                last_error=None,
                                last_status=crep.status,
                                last_success_at=_iso_utc(now),
                                circuit_open=False,
                                circuit_state="closed",
                                effective_batch_limit=next_eff,
                                last_failure_kind=None,
                                last_http_status=None,
                                last_failure_diagnostic=None,
                            )
                        else:
                            _record_consolidation_failure(
                                cfg,
                                state,
                                now,
                                str(crep.error or "; ".join(crep.warnings) or crep.status),
                                active_batch_limit=active_limit,
                                failure_kind=getattr(crep, "failure_kind", None),
                                http_status=getattr(crep, "http_status", None),
                                diagnostic=getattr(crep, "diagnostic", None) or None,
                                force_open_circuit=half_open_probe,
                            )
                    except Exception as exc:
                        result.consolidation_status = "failed"
                        result.error = f"{type(exc).__name__}: {exc}"
                        result.warnings.append(f"Consolidation failed: {result.error}")
                        exc_kind, exc_status, exc_diag, should_shrink = _classify_consolidation_exception(exc)
                        result.failure_kind = exc_kind
                        _record_consolidation_failure(
                            cfg,
                            state,
                            now,
                            result.error,
                            active_batch_limit=active_limit,
                            failure_kind=exc_kind,
                            http_status=exc_status,
                            diagnostic=exc_diag,
                            should_shrink_batch=should_shrink,
                            force_open_circuit=half_open_probe,
                        )
                    if result.consolidation_status in {"succeeded", "noop"}:
                        try:
                            # Best-effort embed newly produced semantic facts if online.
                            drain2 = service.drain_embeddings(respect_power=not force)
                            result.primary_embedded += drain2.primary_embedded
                            result.fallback_embedded += drain2.fallback_embedded
                        except Exception as exc:
                            result.warnings.append(
                                f"Post-consolidation embedding drain failed: {type(exc).__name__}: {exc}"
                            )
                    try:
                        _write_tick_state(cfg, state)
                    except OSError as exc:
                        result.warnings.append(f"Could not persist tick state: {exc}")
                else:
                    result.consolidation_status = "skipped_no_api_key"
                    result.warnings.append(
                        "Consolidation triggered but MEMORY_CONSOLIDATE_API_KEY not set."
                    )

            if maint_due and callable(getattr(service, "maintain", None)):
                try:
                    mrep = service.maintain(
                        dry_run=False,
                        force=False,
                        respect_power=not force,
                        non_blocking_lock=True,
                        now=now,
                    )
                    result.maintenance_status = mrep.status
                    result.maintenance_actions = list(mrep.actions_taken)
                    result.warnings.extend(mrep.warnings)
                except Exception as exc:
                    result.maintenance_status = "failed"
                    result.warnings.append(
                        f"Low-frequency maintenance failed: {type(exc).__name__}: {exc}"
                    )

            _append_tick_log(cfg, result)
            return result
    except LockTimeoutError:
        result = TickResult(ran=False, skipped_reason="already_running")
        _append_tick_log(cfg, result)
        return result


def get_tick_state_summary(cfg: AppConfig) -> dict[str, Any]:
    """Return a structured snapshot of tick circuit breaker and adaptive batching state."""
    state = _read_tick_state(cfg)
    eff = state.get("effective_batch_limit")
    configured = cfg.consolidator.batch_limit
    effective_active = eff if isinstance(eff, int) and 1 <= eff <= configured else configured
    return {
        "circuit_open": bool(state.get("circuit_open", False)),
        "circuit_state": str(state.get("circuit_state") or ("open" if state.get("circuit_open") else "closed")),
        "consecutive_failures": int(state.get("consecutive_failures", 0)),
        "max_consecutive_failures": int(cfg.triggers.max_consecutive_failures),
        "configured_batch_limit": configured,
        "min_batch_limit": int(cfg.consolidator.min_batch_limit),
        "effective_batch_limit": effective_active,
        "batch_degraded": effective_active < configured,
        "adaptive_batch_shrink": bool(cfg.consolidator.adaptive_batch_shrink),
        "last_status": state.get("last_status"),
        "last_failure_at": state.get("last_failure_at"),
        "last_success_at": state.get("last_success_at"),
        "next_retry_after": state.get("next_retry_after"),
        "last_error": state.get("last_error"),
        "last_failure_kind": state.get("last_failure_kind"),
        "last_http_status": state.get("last_http_status"),
        "last_failure_diagnostic": state.get("last_failure_diagnostic"),
    }


def reset_tick_circuit(
    cfg: AppConfig,
    *,
    reset_batch_limit: bool = False,
) -> dict[str, Any]:
    """Reset circuit breaker failure counters and cooldown so consolidation can resume cleanly."""
    with acquire_tick_lock(cfg.paths.locks_dir, timeout_s=5.0):
        state = _read_tick_state(cfg)
        state.update(
            consecutive_failures=0,
            next_retry_after=None,
            last_error=None,
            circuit_open=False,
            circuit_state="closed",
            last_failure_kind=None,
            last_http_status=None,
            last_failure_diagnostic=None,
        )
        if reset_batch_limit:
            state["effective_batch_limit"] = None
        _write_tick_state(cfg, state)
    return get_tick_state_summary(cfg)


def get_tick_health_alert(cfg: AppConfig) -> dict[str, Any] | None:
    """Return a structured alert dict when background consolidation is failing or circuit-opened."""
    state = _read_tick_state(cfg)
    failures = int(state.get("consecutive_failures", 0))
    circuit_open = bool(state.get("circuit_open", False))
    if not circuit_open and failures <= 0:
        return None
    log_path = str(cfg.paths.logs_dir / _TICK_LOG_NAME)
    configured = cfg.consolidator.batch_limit
    eff = state.get("effective_batch_limit")
    effective_active = eff if isinstance(eff, int) and 1 <= eff <= configured else configured
    return {
        "severity": "critical" if circuit_open else "warning",
        "source": "agent_memory.tick",
        "circuit_open": circuit_open,
        "circuit_state": str(state.get("circuit_state") or ("open" if circuit_open else "closed")),
        "consecutive_failures": failures,
        "last_failure_at": state.get("last_failure_at"),
        "next_retry_after": state.get("next_retry_after"),
        "last_error": state.get("last_error"),
        "last_failure_kind": state.get("last_failure_kind"),
        "last_http_status": state.get("last_http_status"),
        "effective_batch_limit": effective_active,
        "last_failure_diagnostic": state.get("last_failure_diagnostic"),
        "log_path": log_path,
        "action_hint": (
            f"Background consolidation {'circuit is OPEN (paused)' if circuit_open else 'failed'}. "
            f"Inspect {log_path} and inform the user; run 'agent-memory tick --force' after fixing."
        ),
    }


def _classify_consolidation_exception(
    exc: Exception,
) -> tuple[str, int | None, dict[str, Any] | None, bool]:
    if isinstance(exc, ConsolidationCallError):
        return (
            exc.failure_kind,
            exc.http_status,
            exc.to_diagnostic_dict(),
            exc.should_shrink_batch,
        )
    if isinstance(exc, TimeoutError):
        return ("timeout", None, {"failure_kind": "timeout", "cause": type(exc).__name__}, True)
    if isinstance(exc, ConnectionError):
        return ("connection", None, {"failure_kind": "connection", "cause": type(exc).__name__}, True)
    return ("unknown", None, {"failure_kind": "unknown", "cause": type(exc).__name__}, False)


def _recover_batch_limit(
    cfg: AppConfig,
    current_effective: int | None,
    *,
    had_items: bool,
) -> int | None:
    if not cfg.consolidator.adaptive_batch_shrink or current_effective is None:
        return None
    configured = cfg.consolidator.batch_limit
    if current_effective >= configured:
        return None
    if not had_items:
        return current_effective
    factor = cfg.consolidator.batch_shrink_factor
    step_up = max(current_effective + 1, int(round(current_effective / factor)))
    if step_up >= configured:
        return None
    return step_up


def _record_consolidation_failure(
    cfg: AppConfig,
    state: dict[str, Any],
    now: datetime,
    error: str,
    *,
    active_batch_limit: int | None = None,
    failure_kind: str | None = None,
    http_status: int | None = None,
    diagnostic: dict[str, Any] | None = None,
    should_shrink_batch: bool = False,
    force_open_circuit: bool = False,
) -> None:
    failures = int(state.get("consecutive_failures", 0)) + 1
    base = max(0.0, cfg.triggers.retry_backoff_base_minutes)
    maximum = max(0.0, cfg.triggers.retry_backoff_max_minutes)
    delay_minutes = min(base * (2 ** (failures - 1)), maximum)
    is_open = force_open_circuit or failures >= max(1, cfg.triggers.max_consecutive_failures)

    next_eff = state.get("effective_batch_limit")
    if should_shrink_batch and cfg.consolidator.adaptive_batch_shrink:
        cur_limit = (
            active_batch_limit
            if isinstance(active_batch_limit, int) and active_batch_limit > 0
            else (
                next_eff
                if isinstance(next_eff, int) and next_eff > 0
                else cfg.consolidator.batch_limit
            )
        )
        shrunk = compute_shrunk_batch_limit(
            cur_limit,
            min_batch_limit=cfg.consolidator.min_batch_limit,
            shrink_factor=cfg.consolidator.batch_shrink_factor,
        )
        if shrunk < cfg.consolidator.batch_limit:
            next_eff = shrunk

    state.update(
        consecutive_failures=failures,
        last_failure_at=_iso_utc(now),
        next_retry_after=_iso_utc(now + timedelta(minutes=delay_minutes)),
        last_error=error,
        last_status="failed",
        circuit_open=is_open,
        circuit_state="open" if is_open else "closed",
        effective_batch_limit=next_eff,
        last_failure_kind=failure_kind,
        last_http_status=http_status,
        last_failure_diagnostic=diagnostic,
    )


def _resolve_background_python(cfg: AppConfig) -> str:
    """Prefer pythonw.exe (GUI subsystem: guaranteed zero console/Terminal popup on Windows)."""
    venv_scripts = cfg.paths.root_dir / ".venv" / "Scripts"
    for cand in (venv_scripts / "pythonw.exe", venv_scripts / "python.exe"):
        if cand.is_file():
            return str(cand)
    exe = Path(sys.executable)
    sibling_pyw = exe.with_name("pythonw.exe")
    if sibling_pyw.is_file():
        return str(sibling_pyw)
    return str(exe)


def spawn_background_tick(cfg: AppConfig) -> bool:
    """Fire-and-forget windowless subprocess running `pythonw -m agent_memory.tick`.

    NOTE: Never combine CREATE_NO_WINDOW with DETACHED_PROCESS on Windows 11 — they conflict
    and cause Windows Terminal to pop up a tab with error 0x800700e8.
    """
    if os.environ.get("AGENT_MEMORY_DISABLE_BG_TICK", "").strip().lower() in {"1", "true", "yes"}:
        return False
    try:
        py_exe = _resolve_background_python(cfg)
        kwargs: dict[str, object] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }
        if os.name == "nt":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0  # SW_HIDE
            kwargs["startupinfo"] = si
            kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            )
        subprocess.Popen(
            [py_exe, "-m", "agent_memory.tick", "--root", str(cfg.paths.root_dir)],
            **kwargs,  # type: ignore[arg-type]
        )
        return True
    except Exception:
        return False


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Short-lived Agent Memory Hub maintenance tick.")
    parser.add_argument("--root", default=None, help="Root directory override")
    parser.add_argument("--force", action="store_true", help="Force drain and consolidation check")
    args = parser.parse_args()
    cfg = load_config(args.root)
    res = run_tick(cfg, force=args.force)
    print(json.dumps(res.__dict__, ensure_ascii=False))


if __name__ == "__main__":
    main()
