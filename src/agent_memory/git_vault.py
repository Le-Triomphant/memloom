"""Local Git snapshot manager for vault/ source-of-truth rollback safety."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from agent_memory.config import AppConfig


class VaultGitError(RuntimeError):
    """Raised when a vault Git operation fails unexpectedly."""


def _find_git() -> str:
    git_exe = shutil.which("git")
    if git_exe:
        return git_exe
    fallback = Path(r"C:\Program Files\Git\cmd\git.exe")
    if fallback.is_file():
        return str(fallback)
    raise VaultGitError("git executable not found in PATH or C:\\Program Files\\Git\\cmd\\git.exe")


def _run_git(
    vault_dir: Path,
    args: list[str],
    *,
    check: bool = True,
    timeout_s: int = 30,
) -> subprocess.CompletedProcess[str]:
    git_exe = _find_git()
    proc = subprocess.run(
        [git_exe, *args],
        cwd=str(vault_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if check and proc.returncode != 0:
        raise VaultGitError(
            f"git {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc


def ensure_vault_git_repo(cfg: AppConfig) -> bool:
    """Initialize vault/ as a self-contained local Git repo if not already initialized.

    Caller must hold vault lock before invoking.
    Returns True if initialized/ready, False if auto_commit is disabled.
    """
    if not cfg.vault_git.auto_commit:
        return False

    vault_dir = cfg.paths.vault_dir
    vault_dir.mkdir(parents=True, exist_ok=True)

    git_dir = vault_dir / ".git"
    if not git_dir.exists():
        _run_git(vault_dir, ["init", "-b", "main"])
        _run_git(vault_dir, ["config", "user.name", cfg.vault_git.author_name])
        _run_git(vault_dir, ["config", "user.email", cfg.vault_git.author_email])
        _run_git(vault_dir, ["config", "core.autocrlf", "false"])
        _run_git(vault_dir, ["config", "core.quotepath", "false"])
        # Disable global hooks inside vault repo to prevent external hook interference.
        _run_git(vault_dir, ["config", "core.hooksPath", ".git/hooks-disabled"])

        gitignore = vault_dir / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text("*.tmp\n*.lock\n", encoding="utf-8", newline="\n")
        _run_git(vault_dir, ["add", "-A"])
        _run_git(vault_dir, ["commit", "-m", "chore(vault): initialize memory vault", "--allow-empty"])

    return True


def get_head_commit(cfg: AppConfig) -> str | None:
    """Return current HEAD SHA of vault/ repo, or None if not initialized."""
    vault_dir = cfg.paths.vault_dir
    if not (vault_dir / ".git").exists():
        return None
    proc = _run_git(vault_dir, ["rev-parse", "HEAD"], check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def snapshot_vault(cfg: AppConfig, message: str) -> str | None:
    """Commit all changes under vault/ if dirty and return resulting HEAD SHA.

    Caller must hold vault lock before invoking.
    """
    if not cfg.vault_git.auto_commit:
        return None
    ensure_vault_git_repo(cfg)
    vault_dir = cfg.paths.vault_dir
    status = _run_git(vault_dir, ["status", "--porcelain"]).stdout.strip()
    if not status:
        return get_head_commit(cfg)
    _run_git(vault_dir, ["add", "-A"])
    _run_git(vault_dir, ["commit", "-m", message])
    return get_head_commit(cfg)


def inspect_vault_git(cfg: AppConfig) -> dict[str, Any]:
    """Return read-only health statistics for the local vault/.git repository."""
    vault_dir = cfg.paths.vault_dir
    git_dir = vault_dir / ".git"
    if not git_dir.exists():
        return {
            "initialized": False,
            "auto_commit": cfg.vault_git.auto_commit,
            "head": None,
            "loose_objects": 0,
            "loose_size_kib": 0,
            "in_pack": 0,
            "packs": 0,
            "size_pack_kib": 0,
            "garbage": 0,
            "dirty_files": 0,
            "error": None,
        }

    try:
        co_proc = _run_git(vault_dir, ["count-objects", "-v"], check=False)
        if co_proc.returncode != 0:
            return {
                "initialized": True,
                "auto_commit": cfg.vault_git.auto_commit,
                "head": get_head_commit(cfg),
                "loose_objects": 0,
                "loose_size_kib": 0,
                "in_pack": 0,
                "packs": 0,
                "size_pack_kib": 0,
                "garbage": 0,
                "dirty_files": 0,
                "error": co_proc.stderr.strip() or co_proc.stdout.strip() or f"rc={co_proc.returncode}",
            }

        metrics: dict[str, int] = {}
        for line in co_proc.stdout.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            try:
                metrics[k.strip()] = int(v.strip())
            except ValueError:
                pass

        st_proc = _run_git(vault_dir, ["status", "--porcelain"], check=False)
        dirty_files = (
            len([ln for ln in st_proc.stdout.splitlines() if ln.strip()])
            if st_proc.returncode == 0
            else 0
        )

        return {
            "initialized": True,
            "auto_commit": cfg.vault_git.auto_commit,
            "head": get_head_commit(cfg),
            "loose_objects": metrics.get("count", 0),
            "loose_size_kib": metrics.get("size", 0),
            "in_pack": metrics.get("in-pack", 0),
            "packs": metrics.get("packs", 0),
            "size_pack_kib": metrics.get("size-pack", 0),
            "garbage": metrics.get("garbage", 0),
            "dirty_files": dirty_files,
            "error": None,
        }
    except Exception as exc:
        return {
            "initialized": True,
            "auto_commit": cfg.vault_git.auto_commit,
            "head": None,
            "loose_objects": 0,
            "loose_size_kib": 0,
            "in_pack": 0,
            "packs": 0,
            "size_pack_kib": 0,
            "garbage": 0,
            "dirty_files": 0,
            "error": str(exc),
        }


def run_vault_git_gc(
    cfg: AppConfig,
    *,
    loose_objects_threshold: int = 300,
    loose_size_kib_threshold: int = 16384,
    dry_run: bool = False,
    force: bool = False,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Run threshold-gated `git gc --auto` inside vault/.

    Caller MUST hold `vault` lock when `dry_run=False`.
    """
    before = inspect_vault_git(cfg)
    warnings: list[str] = []

    if not before["initialized"]:
        return {
            "dry_run": dry_run,
            "force": force,
            "due": False,
            "ran": False,
            "skipped_reason": "not_initialized",
            "before": before,
            "after": before,
            "error": None,
            "warnings": warnings,
        }

    if before["error"]:
        warnings.append(f"Skipped vault git gc due to inspect error: {before['error']}")
        return {
            "dry_run": dry_run,
            "force": force,
            "due": False,
            "ran": False,
            "skipped_reason": "inspect_error",
            "before": before,
            "after": before,
            "error": before["error"],
            "warnings": warnings,
        }

    exceeds_threshold = (
        int(before["loose_objects"]) >= int(loose_objects_threshold)
        or int(before["loose_size_kib"]) >= int(loose_size_kib_threshold)
        or int(before["garbage"]) > 0
    )
    due = bool(force or exceeds_threshold)

    if dry_run or not due:
        return {
            "dry_run": dry_run,
            "force": force,
            "due": due,
            "ran": False,
            "skipped_reason": None if due else "below_threshold",
            "before": before,
            "after": before,
            "error": None,
            "warnings": warnings,
        }

    vault_dir = cfg.paths.vault_dir
    try:
        proc = _run_git(
            vault_dir,
            ["gc", "--auto"],
            check=False,
            timeout_s=max(10, int(timeout_s)),
        )
    except subprocess.TimeoutExpired:
        msg = f"git gc --auto timed out after {timeout_s}s"
        warnings.append(msg)
        return {
            "dry_run": False,
            "force": force,
            "due": True,
            "ran": False,
            "skipped_reason": "timeout",
            "before": before,
            "after": inspect_vault_git(cfg),
            "error": msg,
            "warnings": warnings,
        }
    except Exception as exc:
        msg = f"git gc --auto failed: {exc}"
        warnings.append(msg)
        return {
            "dry_run": False,
            "force": force,
            "due": True,
            "ran": False,
            "skipped_reason": "error",
            "before": before,
            "after": inspect_vault_git(cfg),
            "error": msg,
            "warnings": warnings,
        }

    after = inspect_vault_git(cfg)
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"rc={proc.returncode}"
        warnings.append(f"git gc --auto exited with rc={proc.returncode}: {err}")
        return {
            "dry_run": False,
            "force": force,
            "due": True,
            "ran": False,
            "skipped_reason": "git_error",
            "before": before,
            "after": after,
            "error": err,
            "warnings": warnings,
        }

    return {
        "dry_run": False,
        "force": force,
        "due": True,
        "ran": True,
        "skipped_reason": None,
        "before": before,
        "after": after,
        "error": None,
        "warnings": warnings,
    }
