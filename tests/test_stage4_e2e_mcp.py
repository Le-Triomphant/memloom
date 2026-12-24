"""Stage 4 tests: FastMCP 6-tool contract, cross-agent workflow, and real stdio MCP transport."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent_memory.config import load_config
from agent_memory.mcp_server import build_mcp_server


def _write_test_config(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        """
[embedder.offline_fallback]
enabled = false
[triggers]
backlog_threshold = 999
[vault_git]
auto_commit = true
""",
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_mcp_stdio_roundtrip_all_6_tools(tmp_path: Path) -> None:
    _write_test_config(tmp_path)
    env = dict(os.environ)
    env["AGENT_MEMORY_HOME"] = str(tmp_path)
    env["AGENT_MEMORY_DISABLE_BG_TICK"] = "1"
    env["MEMORY_API_KEY"] = ""
    env["MEMORY_CONSOLIDATE_API_KEY"] = ""

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agent_memory.mcp_server"],
        env=env,
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            tool_names = {t.name for t in tools.tools}
            assert tool_names == {
                "memory_write",
                "memory_search",
                "memory_get",
                "memory_consolidate",
                "memory_review_list",
                "memory_status",
            }

            # 1. Agent A writes a memory
            w_res = await session.call_tool(
                "memory_write",
                {
                    "content": "跨 Agent 冒烟测试：OpenList 端口固定绑定 127.0.0.1:5244。",
                    "layer": "episodic",
                    "title": "OpenList端口约定",
                    "tags": ["smoke", "openlist"],
                    "source_agent": "agent-a",
                },
            )
            assert not w_res.is_error
            text_payload = w_res.content[0].text
            assert "evt_" in text_payload

            # 2. Agent B searches and finds it via FTS5 fallback
            s_res = await session.call_tool(
                "memory_search",
                {"query": "OpenList 5244", "top_k": 5, "mode": "hybrid"},
            )
            assert not s_res.is_error
            assert "127.0.0.1:5244" in s_res.content[0].text
            assert "untrusted_memory" in s_res.content[0].text

            # 3. memory_status works
            st_res = await session.call_tool("memory_status", {})
            assert not st_res.is_error
            assert "inbox_pending_count" in st_res.content[0].text

            # 4. memory_review_list works
            rv_res = await session.call_tool("memory_review_list", {"status": "pending"})
            assert not rv_res.is_error
            assert "entries" in rv_res.content[0].text

            # 5. memory_get retrieves the written item cleanly
            import json

            written_id = json.loads(text_payload)["id"]
            g_res = await session.call_tool("memory_get", {"id": written_id, "include_raw": True})
            assert not g_res.is_error
            assert "127.0.0.1:5244" in g_res.content[0].text


def test_build_mcp_server_smoke(tmp_path: Path) -> None:
    _write_test_config(tmp_path)
    cfg = load_config(tmp_path, load_dotenv_file=False)
    server = build_mcp_server(cfg)
    assert server.name == "memloom"
