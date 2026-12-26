"""Static import-layer policy data (allowlist + capability-axis bans + guarded-import exemptions).

Enforced by `tests/test_import_layers.py`. Do not relax rules without updating architecture review notes.
"""

from __future__ import annotations

POLICY_FILE = "tests/_import_policy.py"
INTERNAL_PACKAGE = "agent_memory"
SCOPE: tuple[str, ...] = ("src/agent_memory",)

# Internal allowlist: module key -> allowed internal `agent_memory.*` import prefixes.
# Default-deny: any module not listed here fails with "did not match any rule",
# and any internal import outside the listed prefixes is forbidden.
LAYERS: dict[str, list[str]] = {
    # Package root
    "agent_memory": [],
    # L0: Frozen contracts & zero-business-dependency primitives
    "agent_memory.schema": [],
    "agent_memory.locking": [],
    "agent_memory.power": [],
    "agent_memory.security": [],
    "agent_memory.tokenizer": [],
    "agent_memory.config": [
        "agent_memory.schema",
    ],
    "agent_memory.git_vault": [
        "agent_memory.config",
    ],
    "agent_memory.migrations": [
        "agent_memory.schema",
    ],
    # L1: Persistence & vector backends
    "agent_memory.vault_io": [
        "agent_memory.config",
        "agent_memory.migrations",
        "agent_memory.schema",
        "agent_memory.security",
    ],
    "agent_memory.store_maintenance": [
        "agent_memory.config",
        "agent_memory.locking",
        "agent_memory.migrations",
        "agent_memory.schema",
    ],
    "agent_memory.store": [
        "agent_memory.config",
        "agent_memory.locking",
        "agent_memory.migrations",
        "agent_memory.schema",
        "agent_memory.store_maintenance",
        "agent_memory.tokenizer",
        "agent_memory.vault_io",
    ],
    "agent_memory.embedder": [
        "agent_memory.embedder.base",
    ],
    "agent_memory.embedder.base": [
        "agent_memory.schema",
    ],
    "agent_memory.embedder.cloud_openai": [
        "agent_memory.config",
        "agent_memory.embedder.base",
        "agent_memory.schema",
    ],
    "agent_memory.embedder.local_cpu": [
        "agent_memory.config",
        "agent_memory.embedder.base",
        "agent_memory.schema",
    ],
    "agent_memory.embedder.router": [
        "agent_memory.config",
        "agent_memory.embedder.base",
        "agent_memory.embedder.cloud_openai",
        "agent_memory.embedder.local_cpu",
        "agent_memory.power",
        "agent_memory.schema",
        "agent_memory.store",
    ],
    # L2: Domain orchestration & retrieval
    "agent_memory.config_wizard": [
        "agent_memory.config",
        "agent_memory.schema",
        "agent_memory.security",
    ],
    "agent_memory.archival": [
        "agent_memory.config",
        "agent_memory.git_vault",
        "agent_memory.locking",
        "agent_memory.schema",
        "agent_memory.store",
        "agent_memory.vault_io",
    ],
    "agent_memory.maintenance": [
        "agent_memory.archival",
        "agent_memory.config",
        "agent_memory.git_vault",
        "agent_memory.locking",
        "agent_memory.power",
        "agent_memory.schema",
        "agent_memory.store",
    ],
    "agent_memory.retriever": [
        "agent_memory.config",
        "agent_memory.embedder.router",
        "agent_memory.schema",
        "agent_memory.store",
        "agent_memory.tokenizer",
    ],
    "agent_memory.consolidator": [
        "agent_memory.config",
        "agent_memory.git_vault",
        "agent_memory.locking",
        "agent_memory.schema",
        "agent_memory.security",
        "agent_memory.store",
        "agent_memory.vault_io",
    ],
    "agent_memory.importer": [
        "agent_memory.config",
        "agent_memory.git_vault",
        "agent_memory.locking",
        "agent_memory.schema",
        "agent_memory.security",
        "agent_memory.store",
        "agent_memory.vault_io",
    ],
    "agent_memory.portability": [
        "agent_memory.config",
        "agent_memory.git_vault",
        "agent_memory.locking",
        "agent_memory.migrations",
        "agent_memory.schema",
        "agent_memory.security",
        "agent_memory.store",
        "agent_memory.vault_io",
    ],
    # L3: Application facade (must never depend on L4 entrypoints)
    "agent_memory.service": [
        "agent_memory.archival",
        "agent_memory.config",
        "agent_memory.consolidator",
        "agent_memory.embedder.router",
        "agent_memory.git_vault",
        "agent_memory.locking",
        "agent_memory.maintenance",
        "agent_memory.portability",
        "agent_memory.power",
        "agent_memory.retriever",
        "agent_memory.schema",
        "agent_memory.security",
        "agent_memory.store",
        "agent_memory.vault_io",
    ],
    # L4: Entrypoints & host adapters (composition roots)
    "agent_memory.tick": [
        "agent_memory.config",
        "agent_memory.consolidator",
        "agent_memory.locking",
        "agent_memory.power",
        "agent_memory.schema",
        "agent_memory.service",
    ],
    "agent_memory.mcp_server": [
        "agent_memory.config",
        "agent_memory.schema",
        "agent_memory.service",
        "agent_memory.tick",
    ],
    "agent_memory.web_ui": [],
    "agent_memory.web_server": [
        "agent_memory.config",
        "agent_memory.config_wizard",
        "agent_memory.mcp_server",
        "agent_memory.schema",
        "agent_memory.security",
        "agent_memory.service",
        "agent_memory.tick",
        "agent_memory.web_ui",
    ],
    "agent_memory.cli": [
        "agent_memory.config",
        "agent_memory.config_wizard",
        "agent_memory.git_vault",
        "agent_memory.importer",
        "agent_memory.locking",
        "agent_memory.mcp_server",
        "agent_memory.schema",
        "agent_memory.service",
        "agent_memory.tick",
        "agent_memory.web_server",
    ],
}

# Capability-axis external dependency bans (never let heavy GPU or isolated ML stacks leak across layers).
ENV_FORBIDDEN: list[dict[str, object]] = [
    {
        "id": "no-gpu-frameworks",
        "scope": "agent_memory*",
        "forbidden": [
            "torch",
            "torchvision",
            "torchaudio",
            "ultralytics",
            "cupy",
            "tensorflow",
            "jax",
        ],
        "exempt": [],
        "why": "agent-memory must stay strictly CPU-only and lightweight; never import GPU ML frameworks.",
    },
    {
        "id": "isolate-offline-onnx-stack",
        "scope": "agent_memory*",
        "forbidden": ["onnxruntime", "tokenizers", "numpy"],
        "exempt": ["agent_memory.embedder.local_cpu"],
        "why": "Optional [offline-cpu] runtime stack must remain encapsulated in embedder/local_cpu.py.",
    },
]

# Explicit exemptions for `try: import ... except ...` guarded/fallback imports.
# Every guarded import (both try-body and except-handler fallbacks) must be registered with a reason.
GUARDED_IMPORT_EXEMPT: dict[tuple[str, str], str] = {
    (
        "agent_memory.consolidator",
        "httpx",
    ): "Optional httpx transport error narrowing; falls back cleanly to generic OpenAI errors if absent.",
    (
        "agent_memory.embedder.local_cpu",
        "onnxruntime",
    ): "Optional [offline-cpu] extra; raises OfflineEmbedderUnavailableError when not installed.",
    (
        "agent_memory.embedder.local_cpu",
        "tokenizers",
    ): "Optional [offline-cpu] extra; raises OfflineEmbedderUnavailableError when not installed.",
    (
        "agent_memory.mcp_server",
        "mcp.server.mcpserver",
    ): "Prefer MCP SDK >=1.6 MCPServer class with ImportError fallback to FastMCP.",
    (
        "agent_memory.mcp_server",
        "mcp.server.fastmcp",
    ): "Compatibility fallback when older MCP SDK exposes FastMCP instead of mcp.server.mcpserver.",
}
