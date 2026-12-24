"""Non-destructive idempotent importer for seeding existing Markdown memory files (e.g. Memory.md)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from agent_memory.config import AppConfig
from agent_memory.git_vault import snapshot_vault
from agent_memory.locking import acquire_db_lock, acquire_vault_lock
from agent_memory.schema import (
    MemoryEvent,
    MemoryItem,
    compute_content_hash,
    trust_level_for_layer,
)
from agent_memory.security import SecretDetectedError, scan_and_guard
from agent_memory.store import MemoryStore
from agent_memory.vault_io import append_inbox_event, load_vault_state

_H2_RE = re.compile(r"^##\s+(.+)$")


@dataclass
class ImportReport:
    source_file: str
    sections_found: int = 0
    imported: int = 0
    skipped_duplicate: int = 0
    blocked_secret: int = 0
    imported_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def parse_markdown_sections(markdown_text: str) -> list[tuple[str, str]]:
    """Split a Markdown document by level-2 headings (## ...) into (title, body) pairs."""
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    sections: list[tuple[str, str]] = []
    current_title: str | None = None
    buf: list[str] = []

    for line in lines:
        m = _H2_RE.match(line.strip())
        if m:
            if current_title is not None and "\n".join(buf).strip():
                sections.append((current_title, "\n".join(buf).strip()))
            current_title = m.group(1).strip()
            buf = []
        elif current_title is not None:
            buf.append(line)

    if current_title is not None and "\n".join(buf).strip():
        sections.append((current_title, "\n".join(buf).strip()))
    return sections


def _stable_seed_id(source_name: str, title: str, content_hash: str) -> str:
    digest = hashlib.sha256(f"{source_name}|{title}|{content_hash}".encode("utf-8")).hexdigest()[:16]
    return f"evt_seed_{digest}"


def import_markdown_memory(
    cfg: AppConfig,
    source_path: str | Path,
    *,
    source_agent: str = "seed-importer",
    extra_tags: list[str] | None = None,
) -> ImportReport:
    """Import level-2 sections from a Markdown file into vault/inbox + SQLite idempotently.

    Never modifies or deletes `source_path`.
    """
    src = Path(source_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Seed source file not found: {src}")

    text = src.read_text(encoding="utf-8")
    sections = parse_markdown_sections(text)
    report = ImportReport(source_file=str(src), sections_found=len(sections))
    store = MemoryStore(cfg)
    store.initialize()

    base_tags = ["seed", src.stem.lower()]
    if extra_tags:
        base_tags.extend(extra_tags)

    with acquire_vault_lock(cfg.paths.locks_dir):
        snap = load_vault_state(cfg)
        existing_ids = set(snap.events.keys())
        existing_hashes = {ev.content_hash for ev, _, _ in snap.events.values()}

        newly_written: list[tuple[MemoryEvent, str]] = []
        for title, body in sections:
            guard = scan_and_guard(f"{title}\n{body}", mode="block")
            if not guard.allowed:
                report.blocked_secret += 1
                report.warnings.append(
                    f"Blocked section '{title}' due to secret findings: "
                    + ", ".join(f.rule_name for f in guard.findings)
                )
                continue

            c_hash = compute_content_hash(body)
            ev_id = _stable_seed_id(src.name, title, c_hash)
            if ev_id in existing_ids or c_hash in existing_hashes:
                report.skipped_duplicate += 1
                continue

            event = MemoryEvent(
                id=ev_id,
                layer="episodic",
                source_agent=source_agent,
                title=title,
                content=body,
                tags=base_tags,
                topic_hint=title,
                content_hash=c_hash,
                metadata={"seed_source": str(src)},
            )
            try:
                ref = append_inbox_event(cfg, event)
            except SecretDetectedError as exc:
                report.blocked_secret += 1
                report.warnings.append(f"Blocked section '{title}': {exc}")
                continue
            newly_written.append((event, ref))
            existing_ids.add(ev_id)
            existing_hashes.add(c_hash)
            report.imported += 1
            report.imported_ids.append(ev_id)

        if newly_written:
            snapshot_vault(cfg, f"feat(vault): seed import {len(newly_written)} sections from {src.name}")

            with acquire_db_lock(cfg.paths.locks_dir):
                conn = store.connect()
                try:
                    conn.execute("BEGIN")
                    fps = store.configured_fingerprints()
                    for ev, ref in newly_written:
                        item = MemoryItem(
                            id=ev.id,
                            layer=ev.layer,
                            source_agent=ev.source_agent,
                            source_ref=ref,
                            title=ev.title,
                            l0_summary=ev.title,
                            tags=ev.tags,
                            status="raw",
                            created_at=ev.created_at,
                            updated_at=ev.created_at,
                            supersedes_id=None,
                            content_hash=ev.content_hash,
                            trust_level=trust_level_for_layer(ev.layer),
                        )
                        store.upsert_item_in_tx(conn, item, ev.content, queue_fingerprints=fps)
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
                finally:
                    conn.close()

    return report
