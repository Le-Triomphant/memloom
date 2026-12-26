"""High-level orchestration service shared by MCP server, CLI, and background tick."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

from agent_memory.archival import (
    ArchivalReport,
    archive_cold_memories,
    set_item_lifecycle,
)
from agent_memory.config import AppConfig, ensure_directories
from agent_memory.consolidator import (
    ConsolidationReport,
    apply_review_decision,
    run_consolidation,
)
from agent_memory.embedder.router import DrainReport, EmbedderRouter
from agent_memory.git_vault import inspect_vault_git, snapshot_vault
from agent_memory.locking import acquire_db_lock, acquire_vault_lock, inspect_locks
from agent_memory.maintenance import (
    MaintenanceReport,
    is_maintenance_due,
    run_scheduled_maintenance,
)
from agent_memory.portability import (
    BundleImportReport,
    ExportReport,
    export_portable_bundle,
    import_portable_bundle,
)
from agent_memory.power import get_power_state
from agent_memory.retriever import MemoryRetriever
from agent_memory.schema import (
    DEFAULT_SCOPE,
    Layer,
    LifecycleAction,
    MemoryEvent,
    MemoryItem,
    ProceduralRule,
    ReviewQueueEntry,
    SearchResponse,
    StatusSnapshot,
    TriggerReason,
    normalize_scope,
    parse_utc_iso,
    trust_level_for_layer,
    utc_now_iso,
)
from agent_memory.security import assert_safe_for_vault
from agent_memory.store import DEFAULT_MAX_EMBED_ATTEMPTS, MemoryStore, RebuildReport
from agent_memory.vault_io import (
    append_inbox_event,
    append_review_entry,
    load_vault_state,
    slugify,
    write_procedural_rule,
)


class MemoryService:
    """Unified public API for writing, searching, consolidating, reviewing, and inspecting memories."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        store: MemoryStore | None = None,
        router: EmbedderRouter | None = None,
        read_only: bool = False,
    ) -> None:
        self.cfg = cfg
        if not read_only:
            ensure_directories(cfg)
        self.store = store or MemoryStore(cfg, ensure_dirs=not read_only)
        if not read_only:
            self.store.initialize()
        self.router = router or EmbedderRouter(cfg, self.store)
        self.retriever = MemoryRetriever(cfg, self.store, self.router)

    def write_memory(
        self,
        content: str,
        *,
        layer: Layer = "episodic",
        title: str = "",
        tags: Sequence[str] | None = None,
        source_agent: str = "unknown",
        topic_hint: str | None = None,
        allow_embed_inline: bool = True,
        local_only: bool = False,
        pinned: bool = False,
        scope: str = DEFAULT_SCOPE,
    ) -> dict[str, Any]:
        """Write a new memory to vault SoT + SQLite FTS5 + best-effort vector embedding."""
        assert_safe_for_vault(f"{title}\n{content}")
        norm_scope = normalize_scope(scope)

        with acquire_vault_lock(self.cfg.paths.locks_dir):
            if layer == "procedural":
                slug = slugify(topic_hint or title or "rule", fallback="rule")
                existing_file = self.cfg.paths.procedural_dir / f"{slug}.md"
                if existing_file.is_file():
                    # Protect existing procedural rule from silent overwrite; route through review_queue.
                    entry = ReviewQueueEntry(
                        action_type="update_procedural",
                        target_item_id=None,
                        proposed={
                            "slug": slug,
                            "title": title or slug,
                            "content": content,
                            "tags": list(tags or []),
                            "local_only": local_only,
                            "pinned": pinned,
                            "scope": norm_scope,
                        },
                        evidence_ids=[],
                        reason=f"Existing procedural rule '{slug}' protected; queued by {source_agent}.",
                    )
                    append_review_entry(self.cfg, entry)
                    with acquire_db_lock(self.cfg.paths.locks_dir):
                        conn = self.store.connect()
                        try:
                            conn.execute("BEGIN")
                            self.store.project_review_entry(conn, entry)
                            conn.execute("COMMIT")
                        finally:
                            conn.close()
                    return {
                        "id": entry.id,
                        "layer": "procedural",
                        "scope": norm_scope,
                        "indexed_fts": False,
                        "embed_status": "queued",
                        "review_queued": True,
                        "review_id": entry.id,
                    }

                rule = ProceduralRule(
                    slug=slug,
                    title=title or slug,
                    content=content,
                    tags=list(tags or []),
                    approved_by=source_agent,
                    local_only=local_only,
                    pinned=pinned,
                    scope=norm_scope,
                )
                ref = write_procedural_rule(self.cfg, rule)
                snapshot_vault(self.cfg, f"feat(vault): add procedural rule {slug}")
                item = MemoryItem(
                    id=rule.id,
                    layer="procedural",
                    source_agent=source_agent,
                    source_ref=ref,
                    title=rule.title,
                    l0_summary=rule.title,
                    tags=rule.tags,
                    status="consolidated",
                    created_at=rule.created_at,
                    updated_at=rule.updated_at,
                    supersedes_id=None,
                    content_hash=rule.content_hash,
                    trust_level="procedural_rule",
                    local_only=local_only,
                    pinned=pinned,
                    scope=norm_scope,
                )
                rowids = self.store.upsert_item(item, rule.content)
                embed_status = (
                    self.router.embed_item_chunks_best_effort(rowids, local_only=local_only)
                    if allow_embed_inline
                    else "queued"
                )
                return {
                    "id": rule.id,
                    "layer": "procedural",
                    "source_ref": ref,
                    "indexed_fts": True,
                    "embed_status": embed_status,
                    "local_only": local_only,
                    "pinned": pinned,
                    "scope": norm_scope,
                    "review_queued": False,
                }

            event = MemoryEvent(
                layer=layer,
                source_agent=source_agent,
                title=title.strip(),
                content=content.strip(),
                tags=list(tags or []),
                topic_hint=topic_hint,
                local_only=local_only,
                pinned=pinned,
                scope=norm_scope,
            )
            ref = append_inbox_event(self.cfg, event)
            l0 = event.title or event.content.splitlines()[0][:140]
            item = MemoryItem(
                id=event.id,
                layer=event.layer,
                source_agent=event.source_agent,
                source_ref=ref,
                title=event.title,
                l0_summary=l0,
                tags=event.tags,
                status="raw",
                created_at=event.created_at,
                updated_at=event.created_at,
                supersedes_id=None,
                content_hash=event.content_hash,
                trust_level=trust_level_for_layer(event.layer),
                local_only=local_only,
                pinned=pinned,
                scope=norm_scope,
            )
            rowids = self.store.upsert_item(item, event.content)

        embed_status = (
            self.router.embed_item_chunks_best_effort(rowids, local_only=local_only)
            if allow_embed_inline
            else "queued"
        )
        return {
            "id": event.id,
            "layer": event.layer,
            "source_ref": ref,
            "indexed_fts": True,
            "embed_status": embed_status,
            "local_only": local_only,
            "pinned": pinned,
            "scope": norm_scope,
            "review_queued": False,
        }

    def search_memory(
        self,
        query: str,
        *,
        top_k: int | None = None,
        layers: Sequence[str] | None = None,
        token_budget: int | None = None,
        mode: str = "hybrid",
        record_usage: bool = True,
        include_archived: bool = False,
        scope: str | None = None,
        strict_scope: bool = False,
        include_expired: bool = False,
        as_of: str | None = None,
    ) -> SearchResponse:
        return self.retriever.search(
            query,
            top_k=top_k,
            layers=layers,
            token_budget=token_budget,
            mode=mode,
            record_usage=record_usage,
            include_archived=include_archived,
            scope=scope,
            strict_scope=strict_scope,
            include_expired=include_expired,
            as_of=as_of,
        )

    def get_memory(self, item_id: str, *, include_raw: bool = True) -> dict[str, Any] | None:
        item = self.store.get_item(item_id)
        if item is None:
            return None
        if not include_raw:
            item["chunks"] = [
                {"chunk_idx": c["chunk_idx"], "token_est": c["token_est"]}
                for c in item.get("chunks", [])
            ]
        # Attach provenance chain from vault if this is a semantic fact.
        if item.get("layer") == "semantic":
            snap = load_vault_state(self.cfg)
            pair = snap.facts.get(item_id)
            if pair is not None:
                fact, _ = pair
                item["source_ids"] = fact.source_ids
                item["conflict_with_ids"] = fact.conflict_with_ids
                item["l1_outline"] = fact.l1_outline
        return item

    def consolidate(
        self,
        *,
        dry_run: bool = False,
        limit: int | None = None,
        trigger_reason: TriggerReason = "manual",
    ) -> ConsolidationReport:
        return run_consolidation(
            self.cfg,
            self.store,
            trigger_reason=trigger_reason,
            limit=limit,
            dry_run=dry_run,
        )

    def drain_embeddings(
        self,
        *,
        limit_per_role: int = 128,
        respect_power: bool = True,
    ) -> DrainReport:
        return self.router.drain_pending_embeddings(
            limit_per_role=limit_per_role,
            respect_power=respect_power,
        )

    def review(
        self,
        *,
        status: str | None = "pending",
        action: Literal["approve", "reject"] | None = None,
        review_id: str | None = None,
        note: str = "",
        decided_by: str = "user",
    ) -> dict[str, Any]:
        if action is not None:
            if not review_id:
                raise ValueError("review_id is required when action is 'approve' or 'reject'")
            updated = apply_review_decision(
                self.cfg, self.store, review_id, action, decided_by=decided_by, note=note
            )
            return {"updated": updated.model_dump(mode="json")}
        entries = self.store.list_review_queue(status=status)
        return {"count": len(entries), "entries": entries}

    def rebuild(self, *, preserve_vectors: bool = True) -> RebuildReport:
        return self.store.rebuild(preserve_vectors=preserve_vectors)

    def export_bundle(
        self,
        output_path: str | Path,
        *,
        exclude_local_only: bool = True,
        bundle_format: Literal["auto", "zip", "dir"] = "auto",
        redact_content_paths: bool = False,
    ) -> ExportReport:
        return export_portable_bundle(
            self.cfg,
            output_path,
            exclude_local_only=exclude_local_only,
            bundle_format=bundle_format,
            redact_content_paths=redact_content_paths,
        )

    def import_bundle(
        self,
        input_path: str | Path,
        *,
        dry_run: bool = False,
    ) -> BundleImportReport:
        return import_portable_bundle(
            self.cfg,
            self.store,
            input_path,
            dry_run=dry_run,
        )

    def archive_cold(
        self,
        *,
        dry_run: bool = False,
        min_age_days: float | None = None,
        max_hit_count: int | None = None,
        max_confidence: float | None = None,
        include_raw_episodic: bool | None = None,
        layers: Sequence[str] | None = None,
        now: datetime | None = None,
        actor: str = "archival",
    ) -> ArchivalReport:
        return archive_cold_memories(
            self.cfg,
            self.store,
            dry_run=dry_run,
            min_age_days=min_age_days,
            max_hit_count=max_hit_count,
            max_confidence=max_confidence,
            include_raw_episodic=include_raw_episodic,
            layers=layers,
            now=now,
            actor=actor,
        )

    def set_lifecycle(
        self,
        item_id: str,
        action: LifecycleAction,
        *,
        reason: str = "",
        actor: str = "user",
    ) -> dict[str, Any]:
        return set_item_lifecycle(
            self.cfg,
            self.store,
            item_id,
            action,
            reason=reason,
            actor=actor,
        )

    def gc_vectors(
        self,
        *,
        dry_run: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        return self.store.gc_vectors(dry_run=dry_run, force=force)

    def is_maintenance_due(self, *, now: datetime | None = None) -> bool:
        return is_maintenance_due(self.cfg, now=now)

    def maintain(
        self,
        *,
        dry_run: bool = False,
        force: bool = False,
        respect_power: bool = True,
        include_archival: bool | None = None,
        non_blocking_lock: bool = False,
        now: datetime | None = None,
    ) -> MaintenanceReport:
        return run_scheduled_maintenance(
            self.cfg,
            self.store,
            dry_run=dry_run,
            force=force,
            respect_power=respect_power,
            include_archival=include_archival,
            non_blocking_lock=non_blocking_lock,
            now=now,
        )

    def requeue_dead_letters(
        self,
        *,
        role: str = "all",
        max_attempts: int = DEFAULT_MAX_EMBED_ATTEMPTS,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return self.store.requeue_dead_letters(
            role=role,
            max_attempts=max_attempts,
            dry_run=dry_run,
        )

    def doctor(
        self,
        *,
        max_attempts: int = DEFAULT_MAX_EMBED_ATTEMPTS,
        loose_objects_warn_threshold: int = 500,
        wal_warn_mb: float = 32.0,
        mcp_schema_summary: dict[str, Any] | None = None,
        tick_state_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run comprehensive read-only health diagnostics across SQLite, locks, git vault, and MCP schema."""
        store_health = self.store.inspect_health(max_attempts=max_attempts)
        locks_health = inspect_locks(self.cfg.paths.locks_dir)
        git_health = inspect_vault_git(self.cfg)

        errors: list[str] = []
        warnings: list[str] = []

        if not store_health["sqlite_quick_check"]["ok"]:
            msgs = "; ".join(store_health["sqlite_quick_check"]["messages"])
            errors.append(f"SQLite PRAGMA quick_check failed: {msgs}")

        db_schema = store_health["db_schema"]
        cur_ver = db_schema["current_version"]
        exp_ver = int(db_schema["expected_version"])
        if cur_ver is not None:
            if int(cur_ver) < 0:
                errors.append(
                    f"SQLite PRAGMA user_version ({cur_ver}) is negative/corrupted; "
                    "rebuild or repair the database before continuing."
                )
            elif int(cur_ver) > exp_ver:
                errors.append(
                    f"SQLite PRAGMA user_version ({cur_ver}) is newer than supported version ({exp_ver}); "
                    "upgrade agent-memory before using this database."
                )
            elif int(cur_ver) < exp_ver:
                warnings.append(
                    f"SQLite PRAGMA user_version ({cur_ver}) is behind expected version ({exp_ver}); "
                    "run `agent-memory init` to apply pending schema migrations."
                )

        leak_total = int(store_health["local_only_isolation"]["leak_total"])
        if leak_total > 0:
            iso = store_health["local_only_isolation"]
            errors.append(
                f"local_only privacy leakage into primary vector pipeline detected "
                f"(pending={iso['leaked_pending_embed']}, meta={iso['leaked_chunk_embeddings']}, "
                f"vec={iso['leaked_vec_rows']})."
            )

        dead_total = int(store_health["pending_embed"]["dead_letter_total"])
        if dead_total > 0:
            errors.append(
                f"pending_embed has {dead_total} dead-letter row(s) with attempts >= {max_attempts}; "
                f"run `agent-memory requeue-dead-letters` after resolving the root cause."
            )

        orphan_rows = int(store_health["pending_embed"].get("orphan_rows", 0))
        if orphan_rows > 0:
            errors.append(
                f"pending_embed has {orphan_rows} orphan row(s) referencing missing chunks/items; "
                f"run `agent-memory rebuild` to repair derived cache."
            )

        stale_metas = locks_health["stale_meta_files"]
        if stale_metas:
            names = ", ".join(str(m["meta_file"]) for m in stale_metas)
            errors.append(f"Stale lock metadata detected for dead/invalid PID(s): {names}")

        if locks_health["dangling_tmp_files"]:
            warnings.append(
                f"Dangling temporary lock file(s) found: {', '.join(locks_health['dangling_tmp_files'])}"
            )

        if git_health["error"]:
            warnings.append(f"vault/.git inspection error: {git_health['error']}")
        elif not git_health["initialized"] and self.cfg.vault_git.auto_commit:
            warnings.append("vault/.git is not initialized while vault_git.auto_commit is enabled.")
        elif int(git_health["loose_objects"]) > loose_objects_warn_threshold:
            warnings.append(
                f"vault/.git loose objects ({git_health['loose_objects']}) exceed threshold ({loose_objects_warn_threshold})."
            )

        wal_bytes = int(store_health["db_files"]["wal_bytes"])
        wal_limit_bytes = int(wal_warn_mb * 1024 * 1024)
        if wal_bytes > wal_limit_bytes:
            warnings.append(
                f"SQLite WAL size ({wal_bytes / (1024 * 1024):.2f} MiB) exceeds threshold ({wal_warn_mb:.1f} MiB)."
            )

        orphan_vec = store_health["orphan_vector_spaces"]
        if int(orphan_vec["orphan_total"]) > 0:
            warnings.append(
                f"Detected {orphan_vec['orphan_total']} orphan vector space artifact(s) "
                f"(models={len(orphan_vec['orphan_models'])}, "
                f"unregistered_tables={len(orphan_vec['unregistered_vec_tables'])}, "
                f"pending_fps={len(orphan_vec['orphan_pending_fingerprints'])}); "
                "run `agent-memory gc-vectors --dry-run` to inspect."
            )

        if mcp_schema_summary is not None and not mcp_schema_summary.get("ok", True):
            warnings.append(
                f"MCP tool schema inspection failed: {mcp_schema_summary.get('error', 'unknown error')}"
            )

        if tick_state_summary is not None:
            if tick_state_summary.get("circuit_open"):
                kind = tick_state_summary.get("last_failure_kind") or "unknown"
                warnings.append(
                    "Background consolidation circuit breaker is OPEN "
                    f"(consecutive_failures={tick_state_summary.get('consecutive_failures', 0)}, "
                    f"last_failure_kind={kind}); inspect logs and run `memloom tick --force` to recover."
                )
            elif int(tick_state_summary.get("consecutive_failures", 0)) > 0:
                kind = tick_state_summary.get("last_failure_kind") or "unknown"
                warnings.append(
                    "Background consolidation recorded recent failures "
                    f"(consecutive_failures={tick_state_summary.get('consecutive_failures', 0)}, "
                    f"last_failure_kind={kind}, "
                    f"effective_batch_limit={tick_state_summary.get('effective_batch_limit')})."
                )

        checks: dict[str, Any] = {
            "sqlite_quick_check": store_health["sqlite_quick_check"],
            "db_schema": store_health["db_schema"],
            "pending_embed": store_health["pending_embed"],
            "local_only_isolation": store_health["local_only_isolation"],
            "orphan_vector_spaces": orphan_vec,
            "locks": locks_health,
            "vault_git": git_health,
            "db_files": store_health["db_files"],
        }
        if mcp_schema_summary is not None:
            checks["mcp_schema"] = mcp_schema_summary
        if tick_state_summary is not None:
            checks["tick_consolidator"] = tick_state_summary

        status = "error" if errors else ("warn" if warnings else "healthy")
        return {
            "ok": len(errors) == 0,
            "status": status,
            "checked_at": utc_now_iso(),
            "vault_dir": str(self.cfg.paths.vault_dir),
            "db_path": str(self.cfg.paths.db_path),
            "checks": checks,
            "errors": errors,
            "warnings": warnings,
        }

    def status(self) -> StatusSnapshot:
        pending_by_role, coverage_by_role, total_items, total_chunks = self.store.vector_stats()
        conn = self.store.connect()
        try:
            raw_row = conn.execute(
                "SELECT COUNT(*) AS cnt, MIN(created_at) AS oldest FROM items WHERE layer='episodic' AND status='raw' AND local_only=0"
            ).fetchone()
            inbox_pending = int(raw_row["cnt"])
            local_only_cnt = int(
                conn.execute("SELECT COUNT(*) FROM items WHERE local_only=1").fetchone()[0]
            )
            oldest_ts = raw_row["oldest"]
            oldest_age_h: float | None = None
            if oldest_ts:
                delta = datetime.now(timezone.utc) - parse_utc_iso(str(oldest_ts))
                oldest_age_h = round(max(0.0, delta.total_seconds() / 3600.0), 2)

            last_run = conn.execute(
                "SELECT finished_at FROM consolidation_runs WHERE status='succeeded' ORDER BY finished_at DESC LIMIT 1"
            ).fetchone()
            last_cons = str(last_run["finished_at"]) if last_run and last_run["finished_at"] else None

            rev_cnt = int(
                conn.execute("SELECT COUNT(*) FROM review_queue WHERE status='pending'").fetchone()[0]
            )
        finally:
            conn.close()

        pstate = get_power_state()
        warnings: list[str] = []
        if pstate.error:
            warnings.append(f"Power/idle probe note: {pstate.error}")
        if not self.cfg.primary_embed.get_api_key():
            warnings.append("Primary embedding API key (MEMORY_API_KEY) is not set.")
        if not self.cfg.consolidator.get_api_key():
            warnings.append("Consolidation API key (MEMORY_CONSOLIDATE_API_KEY) is not set.")

        return StatusSnapshot(
            vault_dir=str(self.cfg.paths.vault_dir),
            db_path=str(self.cfg.paths.db_path),
            inbox_pending_count=inbox_pending,
            oldest_pending_age_hours=oldest_age_h,
            total_items=total_items,
            total_chunks=total_chunks,
            pending_embed_by_role=pending_by_role,
            vector_coverage_by_role=coverage_by_role,
            primary_fingerprint=self.router.primary.fingerprint.fingerprint_id,
            fallback_fingerprint=(
                self.router.fallback.fingerprint.fingerprint_id if self.router.fallback else None
            ),
            power_on_ac=pstate.on_ac,
            idle_seconds=pstate.idle_seconds,
            last_consolidation_at=last_cons,
            review_pending_count=rev_cnt,
            local_only_count=local_only_cnt,
            warnings=warnings,
        )
