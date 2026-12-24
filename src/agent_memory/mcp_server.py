"""FastMCP stdio server exposing the 6 shared memory tools to MCP-compatible coding agents."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import warnings
from typing import Any, Literal

# Keep stdout 100% pure JSON-RPC for MCP stdio transport.
warnings.filterwarnings("ignore", category=SyntaxWarning)
logging.getLogger("jieba").setLevel(logging.CRITICAL)

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP  # type: ignore[no-redef]

from agent_memory.config import AppConfig, load_config
from agent_memory.schema import DEFAULT_SCOPE, Layer
from agent_memory.service import MemoryService
from agent_memory.tick import get_tick_health_alert, spawn_background_tick


def _attach_health_alert(cfg: AppConfig, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        alert = get_tick_health_alert(cfg)
        if alert is not None:
            payload["health_alert"] = alert
    except Exception:
        pass
    return payload


def build_mcp_server(
    cfg: AppConfig | None = None,
    *,
    service: MemoryService | None = None,
) -> FastMCP:
    env_home = os.environ.get("MEMLOOM_HOME") or os.environ.get("AGENT_MEMORY_HOME")
    app_cfg = cfg or (service.cfg if service is not None else load_config(env_home))
    svc = service or MemoryService(app_cfg)
    mcp = FastMCP("memloom")

    @mcp.tool()
    def memory_write(
        content: str,
        layer: Layer = "episodic",
        title: str = "",
        tags: list[str] | None = None,
        source_agent: str = "unknown",
        topic_hint: str | None = None,
        local_only: bool = False,
        pinned: bool = False,
        scope: str = DEFAULT_SCOPE,
    ) -> dict[str, Any]:
        """Write a memory note (no secrets). Supports local_only, pinned, and optional project scope."""
        res = svc.write_memory(
            content=content,
            layer=layer,
            title=title,
            tags=tags,
            source_agent=source_agent,
            topic_hint=topic_hint,
            allow_embed_inline=True,
            local_only=local_only,
            pinned=pinned,
            scope=scope,
        )
        # Non-blocking background tick check when backlog threshold reached or embedding queued.
        try:
            snap = svc.status()
            if (
                snap.inbox_pending_count >= app_cfg.triggers.backlog_threshold
                or res.get("embed_status") == "queued"
            ):
                spawn_background_tick(app_cfg)
        except Exception:
            pass
        return _attach_health_alert(app_cfg, res)

    @mcp.tool()
    def memory_search(
        query: str,
        top_k: int = 8,
        layers: list[str] | None = None,
        token_budget: int = 2000,
        mode: str = "hybrid",
        include_archived: bool = False,
        scope: str | None = None,
        strict_scope: bool = False,
        include_expired: bool = False,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        """Search memories (hybrid/local/fts). Supports scope filtering, include_archived, and include_expired/as_of."""
        resp = svc.search_memory(
            query=query,
            top_k=top_k,
            layers=layers,
            token_budget=token_budget,
            mode=mode,
            include_archived=include_archived,
            scope=scope,
            strict_scope=strict_scope,
            include_expired=include_expired,
            as_of=as_of,
        )
        return _attach_health_alert(app_cfg, resp.model_dump(mode="json"))

    @mcp.tool()
    def memory_get(id: str, include_raw: bool = True) -> dict[str, Any]:
        """Get a memory item and provenance by ID."""
        item = svc.get_memory(id, include_raw=include_raw)
        if item is None:
            return _attach_health_alert(app_cfg, {"found": False, "id": id})
        return _attach_health_alert(app_cfg, {"found": True, "item": item})

    @mcp.tool()
    def memory_consolidate(dry_run: bool = False, limit: int = 50) -> dict[str, Any]:
        """Run sleep consolidation on pending inbox memories."""
        rep = svc.consolidate(dry_run=dry_run, limit=limit, trigger_reason="manual")
        return _attach_health_alert(app_cfg, rep.__dict__)

    @mcp.tool()
    def memory_review_list(
        status: str = "pending",
        action: Literal["approve", "reject"] | None = None,
        id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """List, approve, or reject review queue proposals."""
        return _attach_health_alert(
            app_cfg,
            svc.review(
                status=status if status != "all" else None,
                action=action,
                review_id=id,
                note=note,
            ),
        )

    @mcp.tool()
    def memory_status() -> dict[str, Any]:
        """Show memory hub backlog, vector coverage, and review counts."""
        snap = svc.status()
        return _attach_health_alert(app_cfg, snap.model_dump(mode="json"))

    return mcp


def get_mcp_tools_schema_summary(
    cfg: AppConfig | None = None,
    *,
    service: MemoryService | None = None,
) -> dict[str, Any]:
    """Return deterministic MCP tool parameter summary and SHA-256 digest for cache-drift checks."""
    server = build_mcp_server(cfg, service=service)
    tool_manager = getattr(server, "_tool_manager", None)
    if tool_manager is not None and hasattr(tool_manager, "list_tools"):
        raw_tools = tool_manager.list_tools()
    else:
        raw_tools = asyncio.run(server.list_tools())

    canonical_tools: list[dict[str, Any]] = []
    for tool in sorted(raw_tools, key=lambda t: str(getattr(t, "name", ""))):
        name = str(getattr(tool, "name", ""))
        schema_obj = (
            getattr(tool, "parameters", None)
            or getattr(tool, "input_schema", None)
            or getattr(tool, "inputSchema", None)
            or {}
        )
        if not isinstance(schema_obj, dict):
            schema_obj = {}
        props = schema_obj.get("properties")
        prop_names = sorted(props.keys()) if isinstance(props, dict) else []
        required = sorted(str(x) for x in (schema_obj.get("required") or []))
        canonical_json = json.dumps(schema_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        canonical_tools.append(
            {
                "name": name,
                "parameters": prop_names,
                "required": required,
                "input_schema_sha256": hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:16],
            }
        )

    bundle = json.dumps(canonical_tools, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "ok": True,
        "tool_count": len(canonical_tools),
        "schema_sha256": hashlib.sha256(bundle.encode("utf-8")).hexdigest(),
        "tools": canonical_tools,
    }


def main() -> None:
    server = build_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
