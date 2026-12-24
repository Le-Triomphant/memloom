"""Ordered, reentrant cross-process locks for vault operations."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import random
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class LockTimeoutError(TimeoutError):
    """Raised when a lock cannot be acquired before its timeout."""


class LockOrderError(RuntimeError):
    """Raised when a lock is acquired in violation of the lock hierarchy."""


_LEVELS = {"tick": 0, "maintenance": 1, "vault": 2, "db": 3}
_FILES = {
    "tick": "tick.lock",
    "maintenance": "maintenance.lock",
    "vault": "vault.lock",
    "db": "db.lock",
}
_thread_state = threading.local()


@dataclass
class _HeldLock:
    path: Path
    file_obj: object
    ref_count: int = 1


def _held_locks() -> dict[str, _HeldLock]:
    held = getattr(_thread_state, "held", None)
    if held is None:
        held = {}
        _thread_state.held = held
    return held


def _frames() -> list[tuple[str, object]]:
    frames = getattr(_thread_state, "frames", None)
    if frames is None:
        frames = []
        _thread_state.frames = frames
    return frames


def _try_os_lock(file_obj: object) -> None:
    file_obj.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(file_obj.fileno(), msvcrt.LK_NBLCK, 1)
        return
    import fcntl

    fcntl.lockf(file_obj.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB, 1, 0, os.SEEK_SET)


def _unlock_os(file_obj: object) -> None:
    file_obj.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(file_obj.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.lockf(file_obj.fileno(), fcntl.LOCK_UN, 1, 0, os.SEEK_SET)


def _is_lock_contention(exc: OSError) -> bool:
    return exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK, errno.EPERM) or getattr(exc, "winerror", None) in (33, 36)


def _write_owner_metadata(path: Path) -> None:
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    payload = {
        "pid": os.getpid(),
        "acquired_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    temp_path = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        temp_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8", newline="\n")
        os.replace(temp_path, meta_path)
    except OSError:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _remove_owner_metadata(path: Path) -> None:
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        if payload.get("pid") == os.getpid():
            meta_path.unlink(missing_ok=True)
    except (OSError, ValueError, AttributeError):
        pass


@contextmanager
def _acquire(name: str, locks_dir: Path, timeout_s: float) -> Iterator[None]:
    if timeout_s < 0:
        raise ValueError("timeout_s must be non-negative")
    locks_dir = Path(locks_dir)
    path = (locks_dir / _FILES[name]).resolve()
    held = _held_locks()
    frames = _frames()

    existing = held.get(name)
    if existing is not None:
        if existing.path != path:
            raise LockOrderError(f"Reentrant {name} lock resolved to a different path")
        existing.ref_count += 1
        token = object()
        frames.append((name, token))
        try:
            yield
        finally:
            _release_frame(name, token, held, frames)
        return

    requested_level = _LEVELS[name]
    higher = [held_name for held_name in held if _LEVELS[held_name] > requested_level]
    if higher:
        raise LockOrderError(
            f"Cannot acquire {name} lock while holding higher-level lock(s): {', '.join(sorted(higher))}"
        )

    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_path = locks_dir / _FILES[name]
    file_obj = lock_path.open("a+b")
    try:
        file_obj.seek(0, os.SEEK_END)
        if file_obj.tell() < 1:
            file_obj.write(b"\0")
            file_obj.flush()
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                _try_os_lock(file_obj)
                break
            except OSError as exc:
                if not _is_lock_contention(exc):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LockTimeoutError(f"Timed out acquiring {name} lock after {timeout_s:.3f}s") from exc
                time.sleep(min(remaining, 0.035 + random.uniform(0.0, 0.025)))
        _write_owner_metadata(lock_path)
    except BaseException:
        file_obj.close()
        raise

    held[name] = _HeldLock(path=path, file_obj=file_obj)
    token = object()
    frames.append((name, token))
    try:
        yield
    finally:
        _release_frame(name, token, held, frames)


def _release_frame(name: str, token: object, held: dict[str, _HeldLock], frames: list[tuple[str, object]]) -> None:
    for index in range(len(frames) - 1, -1, -1):
        if frames[index][1] is token:
            del frames[index]
            break
    lock = held.get(name)
    if lock is None:
        return
    lock.ref_count -= 1
    if lock.ref_count == 0:
        try:
            _remove_owner_metadata(lock.path)
            _unlock_os(lock.file_obj)
        finally:
            lock.file_obj.close()
            held.pop(name, None)


@contextmanager
def acquire_vault_lock(locks_dir: Path, timeout_s: float = 15.0) -> Iterator[None]:
    """Acquire the level-2 vault lock."""
    with _acquire("vault", locks_dir, timeout_s):
        yield


@contextmanager
def acquire_db_lock(locks_dir: Path, timeout_s: float = 15.0) -> Iterator[None]:
    """Acquire the level-3 database lock."""
    with _acquire("db", locks_dir, timeout_s):
        yield


@contextmanager
def acquire_maintenance_lock(locks_dir: Path, timeout_s: float = 30.0) -> Iterator[None]:
    """Acquire the exclusive level-1 maintenance lock."""
    with _acquire("maintenance", locks_dir, timeout_s):
        yield


@contextmanager
def acquire_tick_lock(locks_dir: Path, timeout_s: float = 0.0) -> Iterator[None]:
    """Acquire the non-blocking level-0 single-instance tick lock."""
    with _acquire("tick", locks_dir, timeout_s):
        yield


def is_process_alive(pid: int) -> bool:
    """Return True if a process with the given positive PID currently exists."""
    if pid <= 0:
        return False
    if os.name == "nt":
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        open_process = kernel32.OpenProcess
        open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        open_process.restype = wintypes.HANDLE

        get_exit_code = kernel32.GetExitCodeProcess
        get_exit_code.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        get_exit_code.restype = wintypes.BOOL

        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [wintypes.HANDLE]
        close_handle.restype = wintypes.BOOL

        handle = open_process(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            exit_code = wintypes.DWORD()
            if get_exit_code(handle, ctypes.byref(exit_code)):
                return int(exit_code.value) == STILL_ACTIVE
            return True
        finally:
            close_handle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _probe_lock_held(name: str, lock_path: Path) -> bool:
    """Non-destructively probe whether `lock_path` is currently locked by this or another process."""
    held = _held_locks().get(name)
    if held is not None and held.path == lock_path.resolve():
        return True
    if not lock_path.is_file():
        return False
    try:
        with lock_path.open("r+b") as fh:
            fh.seek(0, os.SEEK_END)
            if fh.tell() < 1:
                return False
            try:
                _try_os_lock(fh)
            except OSError as exc:
                if _is_lock_contention(exc):
                    return True
                return False
            try:
                _unlock_os(fh)
            except OSError:
                pass
            return False
    except OSError as exc:
        return _is_lock_contention(exc)


def inspect_locks(locks_dir: Path) -> dict[str, Any]:
    """Inspect lock directory for active locks, stale owner metadata, and dangling temp files."""
    locks_dir = Path(locks_dir)
    if not locks_dir.exists():
        return {
            "locks_dir": str(locks_dir),
            "exists": False,
            "active_locks": [],
            "stale_meta_files": [],
            "dangling_tmp_files": [],
            "unknown_lock_files": [],
            "ok": True,
        }

    known_lock_names = set(_FILES.values())
    active_locks: list[dict[str, Any]] = []
    stale_meta_files: list[dict[str, Any]] = []
    dangling_tmp_files: list[str] = []
    unknown_lock_files: list[str] = []

    for name, filename in _FILES.items():
        lock_path = locks_dir / filename
        meta_path = lock_path.with_suffix(lock_path.suffix + ".meta.json")
        is_held = _probe_lock_held(name, lock_path)

        meta_payload: dict[str, Any] | None = None
        meta_parse_error: str | None = None
        if meta_path.is_file():
            try:
                raw_obj = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw_obj, dict):
                    meta_payload = raw_obj
                else:
                    meta_parse_error = "metadata JSON root is not an object"
            except (OSError, ValueError) as exc:
                meta_parse_error = str(exc)

        if is_held:
            active_locks.append(
                {
                    "name": name,
                    "lock_file": filename,
                    "pid": meta_payload.get("pid") if meta_payload else None,
                    "acquired_at": meta_payload.get("acquired_at") if meta_payload else None,
                }
            )
            continue

        if meta_path.is_file():
            pid_raw = meta_payload.get("pid") if meta_payload else None
            pid_int = pid_raw if isinstance(pid_raw, int) and not isinstance(pid_raw, bool) else None
            alive = is_process_alive(pid_int) if pid_int is not None else False
            if meta_parse_error is not None or not alive:
                stale_meta_files.append(
                    {
                        "name": name,
                        "meta_file": meta_path.name,
                        "pid": pid_int,
                        "pid_alive": alive,
                        "acquired_at": meta_payload.get("acquired_at") if meta_payload else None,
                        "error": meta_parse_error,
                    }
                )

    for child in sorted(locks_dir.iterdir()):
        if not child.is_file():
            continue
        if child.name.endswith(".tmp"):
            dangling_tmp_files.append(child.name)
        elif child.name.endswith(".lock") and child.name not in known_lock_names:
            unknown_lock_files.append(child.name)

    return {
        "locks_dir": str(locks_dir),
        "exists": True,
        "active_locks": active_locks,
        "stale_meta_files": stale_meta_files,
        "dangling_tmp_files": dangling_tmp_files,
        "unknown_lock_files": unknown_lock_files,
        "ok": len(stale_meta_files) == 0,
    }
