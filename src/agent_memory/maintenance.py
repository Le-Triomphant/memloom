"""Low-frequency anti-bloat maintenance gate and orchestrator.

Deep L2 module with a narrow public surface:
- `MaintenanceReport`: structured dry-run / execution summary
- `is_maintenance_due(...)`: ultra-cheap timestamp gate reading only `cache/maintenance_state.json`
- `run_scheduled_maintenance(...)`: coordinates optional cold-zone archival, `vault/.git` `git gc --auto`,
  SQLite `PRAGMA wal_checkpoint(TRUNCATE)`, and monthly disk/power-gated `VACUUM` under strict
  `maintenance -> vault -> db` lock ordering.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from agent_memory.archival import archive_cold_memories
from agent_memory.config import AppConfig
from agent_memory.git_vault import inspect_vault_git, run_vault_git_gc
from agent_memory.locking import (
    LockTimeoutError,
    acquire_maintenance_lock,
    acquire_vault_lock,
)
from agent_memory.power import PowerState, get_power_state
from agent_memory.schema import parse_utc_iso
from agent_memory.store import MemoryStore

_MAINTENANCE_STATE_NAME = "maintenance_state.json"
_TRANSIENT_RETRY_HOURS = 6.0


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)


def _iso_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _empty_maintenance_state() -> dict[str, Any]:
    return {
        "last_check_at": None,
        "next_retry_after": None,
        "last_git_gc_at": None,
        "last_wal_checkpoint_at": None,
        "last_vacuum_at": None,
        "last_archival_at": None,
        "last_status": None,
        "last_actions": [],
        "last_warnings": [],
    }


def _read_maintenance_state(cfg: AppConfig) -> dict[str, Any]:
    state = _empty_maintenance_state()
    path = cfg.paths.cache_dir / _MAINTENANCE_STATE_NAME
    try:
        with path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if not isinstance(loaded, dict):
            return state
        for key in state:
            if key in loaded:
                state[key] = loaded[key]
        if not isinstance(state["last_actions"], list):
            state["last_actions"] = []
        if not isinstance(state["last_warnings"], list):
            state["last_warnings"] = []
        return state
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        return state


def _write_maintenance_state(cfg: AppConfig, state: dict[str, Any]) -> None:
    path = cfg.paths.cache_dir / _MAINTENANCE_STATE_NAME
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


def _interval_elapsed(last_iso: Any, interval_days: float, now_dt: datetime) -> bool:
    if not isinstance(last_iso, str) or not last_iso.strip():
        return True
    try:
        prev = parse_utc_iso(last_iso)
    except ValueError:
        return True
    elapsed_days = (now_dt - prev).total_seconds() / 86400.0
    return elapsed_days >= float(interval_days)


def is_maintenance_due(cfg: AppConfig, *, now: datetime | None = None) -> bool:
    """Fast-path check reading only `maintenance_state.json`; zero DB or Git I/O."""
    if not cfg.maintenance.enabled:
        return False
    now_dt = _utc_now(now)
    state = _read_maintenance_state(cfg)
    retry_after = state.get("next_retry_after")
    if isinstance(retry_after, str) and retry_after.strip():
        try:
            return now_dt >= parse_utc_iso(retry_after)
        except ValueError:
            return True
    return _interval_elapsed(state.get("last_check_at"), cfg.maintenance.check_interval_days, now_dt)


@dataclass
class MaintenanceReport:
    status: str  # "ran" | "noop" | "dry_run" | "not_due" | "disabled" | "skipped_locked"
    dry_run: bool
    force: bool
    checked_at: str
    due: bool
    vacuum_interval_due: bool
    actions_taken: list[str] = field(default_factory=list)
    power: dict[str, Any] = field(default_factory=dict)
    archival: dict[str, Any] = field(default_factory=dict)
    git_gc: dict[str, Any] = field(default_factory=dict)
    sqlite: dict[str, Any] = field(default_factory=dict)
    state_before: dict[str, Any] = field(default_factory=dict)
    state_after: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _power_summary(pstate: PowerState, *, respect_power: bool) -> dict[str, Any]:
    return {
        "respect_power": respect_power,
        "on_ac": pstate.on_ac,
        "battery_percent": pstate.battery_percent,
        "idle_seconds": pstate.idle_seconds,
        "session_interactive": pstate.session_interactive,
        "error": pstate.error,
    }


def run_scheduled_maintenance(
    cfg: AppConfig,
    store: MemoryStore,
    *,
    dry_run: bool = False,
    force: bool = False,
    respect_power: bool = True,
    include_archival: bool | None = None,
    non_blocking_lock: bool = False,
    now: datetime | None = None,
) -> MaintenanceReport:
    """Run low-frequency anti-bloat maintenance with strict lock, power, and disk-space gates.

    Lock order is strictly `maintenance -> vault -> db` (inner locks are acquired and released
    separately per phase so `vault` is never acquired while holding `db`).
    """
    now_dt = _utc_now(now)
    now_iso = _iso_utc(now_dt)
    mcfg = cfg.maintenance
    state = _read_maintenance_state(cfg)
    state_before = dict(state)

    retry_after = state.get("next_retry_after")
    if isinstance(retry_after, str) and retry_after.strip():
        try:
            retry_due = now_dt >= parse_utc_iso(retry_after)
        except ValueError:
            retry_due = True
        check_due = bool(force or retry_due)
    else:
        check_due = bool(
            force or _interval_elapsed(state.get("last_check_at"), mcfg.check_interval_days, now_dt)
        )
    vacuum_interval_due = bool(
        force or _interval_elapsed(state.get("last_vacuum_at"), mcfg.vacuum_interval_days, now_dt)
    )
    effective_archival = cfg.archival.auto_in_tick if include_archival is None else bool(include_archival)

    if not dry_run and not force and not mcfg.enabled:
        return MaintenanceReport(
            status="disabled",
            dry_run=False,
            force=False,
            checked_at=now_iso,
            due=False,
            vacuum_interval_due=False,
            state_before=state_before,
            state_after=state_before,
        )

    if not dry_run and not check_due:
        return MaintenanceReport(
            status="not_due",
            dry_run=False,
            force=False,
            checked_at=now_iso,
            due=False,
            vacuum_interval_due=vacuum_interval_due,
            state_before=state_before,
            state_after=state_before,
        )

    pstate = get_power_state()
    power_info = _power_summary(pstate, respect_power=respect_power)
    allow_git_gc_power = (
        (not respect_power)
        or (not mcfg.git_gc_skip_on_battery)
        or (pstate.on_ac is not False)
    )
    allow_vacuum_power = (
        (not respect_power)
        or (not mcfg.vacuum_require_ac)
        or (pstate.on_ac is True)
    )

    wal_min_bytes = int(mcfg.wal_checkpoint_min_mb * 1024 * 1024)
    vac_min_reclaim_bytes = int(mcfg.vacuum_min_reclaimable_mb * 1024 * 1024)
    vac_min_free_bytes = int(mcfg.vacuum_min_free_disk_mb * 1024 * 1024)

    warnings: list[str] = []

    if dry_run:
        archival_info: dict[str, Any]
        if not effective_archival:
            archival_info = {
                "enabled": False,
                "ran": False,
                "skipped_reason": "disabled_by_config",
                "candidates_count": 0,
                "archived_count": 0,
            }
        elif not cfg.paths.db_path.is_file():
            archival_info = {
                "enabled": True,
                "ran": False,
                "skipped_reason": "db_not_found",
                "candidates_count": 0,
                "archived_count": 0,
            }
        else:
            arep = archive_cold_memories(cfg, store, dry_run=True, now=now_dt, actor="tick_maintenance")
            archival_info = {
                "enabled": True,
                "ran": False,
                "due": len(arep.candidates) > 0,
                "skipped_reason": None if arep.candidates else "no_candidates",
                "scanned_count": arep.scanned_count,
                "candidates_count": len(arep.candidates),
                "archived_count": 0,
                "thresholds": arep.thresholds,
            }
            warnings.extend(arep.warnings)

        if not allow_git_gc_power:
            git_before = inspect_vault_git(cfg)
            git_info: dict[str, Any] = {
                "dry_run": True,
                "force": force,
                "due": False,
                "ran": False,
                "skipped_reason": "on_battery",
                "before": git_before,
                "after": git_before,
                "error": None,
                "warnings": [],
            }
        else:
            git_info = run_vault_git_gc(
                cfg,
                loose_objects_threshold=mcfg.git_gc_loose_objects_threshold,
                loose_size_kib_threshold=mcfg.git_gc_loose_size_kib_threshold,
                dry_run=True,
                force=force,
                timeout_s=mcfg.git_gc_timeout_s,
            )
            warnings.extend(git_info.get("warnings", []))

        run_vacuum_allowed = vacuum_interval_due and allow_vacuum_power
        sqlite_info = store.compact_storage(
            run_wal_checkpoint=True,
            run_vacuum=run_vacuum_allowed,
            wal_min_bytes=wal_min_bytes,
            vacuum_min_freelist_ratio=mcfg.vacuum_min_freelist_ratio,
            vacuum_min_reclaimable_bytes=vac_min_reclaim_bytes,
            vacuum_min_free_disk_ratio=mcfg.vacuum_min_free_disk_ratio,
            vacuum_min_free_disk_bytes=vac_min_free_bytes,
            dry_run=True,
            force=force,
            busy_timeout_ms=mcfg.busy_timeout_ms,
        )
        if not run_vacuum_allowed and sqlite_info.get("vacuum_skipped_reason") == "disabled":
            sqlite_info["vacuum_skipped_reason"] = (
                "interval_not_due" if not vacuum_interval_due else "ac_power_required"
            )
        warnings.extend(sqlite_info.get("warnings", []))

        return MaintenanceReport(
            status="dry_run",
            dry_run=True,
            force=force,
            checked_at=now_iso,
            due=check_due,
            vacuum_interval_due=vacuum_interval_due,
            actions_taken=[],
            power=power_info,
            archival=archival_info,
            git_gc=git_info,
            sqlite=sqlite_info,
            state_before=state_before,
            state_after=state_before,
            warnings=warnings,
        )

    lock_timeout_s = 0.0 if non_blocking_lock else 30.0
    try:
        with acquire_maintenance_lock(cfg.paths.locks_dir, timeout_s=lock_timeout_s):
            actions_taken: list[str] = []

            # 1. Optional cold-zone archival (acquires vault -> db internally, then releases both).
            if not effective_archival:
                archival_info = {
                    "enabled": False,
                    "ran": False,
                    "skipped_reason": "disabled_by_config",
                    "archived_count": 0,
                }
            elif not cfg.paths.db_path.is_file():
                archival_info = {
                    "enabled": True,
                    "ran": False,
                    "skipped_reason": "db_not_found",
                    "archived_count": 0,
                }
            else:
                try:
                    arep = archive_cold_memories(
                        cfg,
                        store,
                        dry_run=False,
                        now=now_dt,
                        actor="tick_maintenance",
                    )
                    archival_info = {
                        "enabled": True,
                        "ran": arep.archived_count > 0,
                        "skipped_reason": None if arep.archived_count > 0 else "no_candidates",
                        "scanned_count": arep.scanned_count,
                        "archived_count": arep.archived_count,
                        "thresholds": arep.thresholds,
                    }
                    warnings.extend(arep.warnings)
                    if arep.archived_count > 0:
                        actions_taken.append("archival")
                        state["last_archival_at"] = now_iso
                except Exception as exc:
                    msg = f"Cold-zone archival failed during maintenance: {type(exc).__name__}: {exc}"
                    warnings.append(msg)
                    archival_info = {
                        "enabled": True,
                        "ran": False,
                        "skipped_reason": "error",
                        "archived_count": 0,
                        "error": msg,
                    }

            # 2. Vault Git GC (acquires vault lock under maintenance lock, then releases vault lock).
            if not allow_git_gc_power:
                git_before = inspect_vault_git(cfg)
                git_info = {
                    "dry_run": False,
                    "force": force,
                    "due": False,
                    "ran": False,
                    "skipped_reason": "on_battery",
                    "before": git_before,
                    "after": git_before,
                    "error": None,
                    "warnings": [],
                }
            else:
                try:
                    with acquire_vault_lock(cfg.paths.locks_dir, timeout_s=lock_timeout_s):
                        git_info = run_vault_git_gc(
                            cfg,
                            loose_objects_threshold=mcfg.git_gc_loose_objects_threshold,
                            loose_size_kib_threshold=mcfg.git_gc_loose_size_kib_threshold,
                            dry_run=False,
                            force=force,
                            timeout_s=mcfg.git_gc_timeout_s,
                        )
                    warnings.extend(git_info.get("warnings", []))
                    if git_info.get("ran"):
                        actions_taken.append("git_gc")
                        state["last_git_gc_at"] = now_iso
                except LockTimeoutError:
                    git_info = {
                        "dry_run": False,
                        "force": force,
                        "due": False,
                        "ran": False,
                        "skipped_reason": "vault_lock_busy",
                        "error": None,
                        "warnings": [],
                    }
                    warnings.append("Skipped vault git gc: vault lock busy.")

            # 3. SQLite WAL checkpoint(TRUNCATE) + monthly power/disk-gated VACUUM
            # (reenters maintenance lock and acquires db lock internally).
            run_vacuum_allowed = vacuum_interval_due and allow_vacuum_power
            try:
                sqlite_info = store.compact_storage(
                    run_wal_checkpoint=True,
                    run_vacuum=run_vacuum_allowed,
                    wal_min_bytes=wal_min_bytes,
                    vacuum_min_freelist_ratio=mcfg.vacuum_min_freelist_ratio,
                    vacuum_min_reclaimable_bytes=vac_min_reclaim_bytes,
                    vacuum_min_free_disk_ratio=mcfg.vacuum_min_free_disk_ratio,
                    vacuum_min_free_disk_bytes=vac_min_free_bytes,
                    dry_run=False,
                    force=force,
                    busy_timeout_ms=mcfg.busy_timeout_ms,
                    lock_timeout_s=lock_timeout_s,
                )
                if not run_vacuum_allowed and sqlite_info.get("vacuum_skipped_reason") == "disabled":
                    sqlite_info["vacuum_skipped_reason"] = (
                        "interval_not_due" if not vacuum_interval_due else "ac_power_required"
                    )
                warnings.extend(sqlite_info.get("warnings", []))
                if sqlite_info.get("wal_checkpoint_ran"):
                    actions_taken.append("wal_checkpoint")
                    state["last_wal_checkpoint_at"] = now_iso
                if sqlite_info.get("vacuum_ran"):
                    actions_taken.append("vacuum")
                    state["last_vacuum_at"] = now_iso
            except LockTimeoutError:
                sqlite_info = {
                    "dry_run": False,
                    "force": force,
                    "wal_checkpoint_ran": False,
                    "vacuum_ran": False,
                    "wal_skipped_reason": "db_lock_busy",
                    "vacuum_skipped_reason": "db_lock_busy",
                    "warnings": [],
                }
                warnings.append("Skipped SQLite compaction: db lock busy.")

            transient_retry_reasons: list[str] = []
            if archival_info.get("skipped_reason") == "error":
                transient_retry_reasons.append("archival_error")
            if git_info.get("skipped_reason") in {
                "vault_lock_busy",
                "timeout",
                "error",
                "git_error",
                "inspect_error",
            }:
                transient_retry_reasons.append(f"git_gc:{git_info['skipped_reason']}")
            if sqlite_info.get("wal_checkpoint_busy") or sqlite_info.get("wal_skipped_reason") in {
                "wal_busy",
                "db_busy",
                "db_lock_busy",
            }:
                transient_retry_reasons.append(
                    f"wal:{sqlite_info.get('wal_skipped_reason') or 'busy'}"
                )
            if sqlite_info.get("vacuum_busy") or sqlite_info.get("vacuum_skipped_reason") in {
                "db_busy",
                "db_lock_busy",
            }:
                transient_retry_reasons.append(
                    f"vacuum:{sqlite_info.get('vacuum_skipped_reason') or 'busy'}"
                )

            if transient_retry_reasons:
                retry_hours = min(_TRANSIENT_RETRY_HOURS, max(0.0, mcfg.check_interval_days * 24.0))
                status = "partial" if actions_taken else "deferred_retry"
                state["next_retry_after"] = _iso_utc(now_dt + timedelta(hours=retry_hours))
            else:
                status = "ran" if actions_taken else "noop"
                state["last_check_at"] = now_iso
                state["next_retry_after"] = None
            state["last_status"] = status
            state["last_actions"] = list(actions_taken)
            state["last_warnings"] = list(warnings[:10])
            try:
                _write_maintenance_state(cfg, state)
            except OSError as exc:
                warnings.append(f"Could not persist maintenance state: {exc}")

            return MaintenanceReport(
                status=status,
                dry_run=False,
                force=force,
                checked_at=now_iso,
                due=check_due,
                vacuum_interval_due=vacuum_interval_due,
                actions_taken=actions_taken,
                power=power_info,
                archival=archival_info,
                git_gc=git_info,
                sqlite=sqlite_info,
                state_before=state_before,
                state_after=dict(state),
                warnings=warnings,
            )
    except LockTimeoutError:
        return MaintenanceReport(
            status="skipped_locked",
            dry_run=False,
            force=force,
            checked_at=now_iso,
            due=check_due,
            vacuum_interval_due=vacuum_interval_due,
            power=power_info,
            state_before=state_before,
            state_after=state_before,
            warnings=["Skipped low-frequency maintenance: maintenance lock already held."],
        )
