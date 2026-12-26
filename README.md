# memloom

English | [简体中文](README.zh-CN.md)

**memloom** is a local-first, offline-resilient, security-guarded shared memory hub for single-machine multi-Agent coding workflows (MCP-compatible IDE and CLI assistants).

It keeps durable human-readable records in a Markdown/JSONL `vault/` as the single source of truth, projects them into a rebuildable SQLite index (`FTS5` + `sqlite-vec`), exposes 6 MCP tools over `stdio`, and runs sleep consolidation with strict provenance and human-review gates.

## Key Features

- **Dual Vector Spaces & Fingerprint Isolation**: Separates online primary embeddings from local CPU fallback embeddings via `EmbeddingFingerprint`, avoiding vector-space mixing when models change. Supports three-tier graceful degradation: `hybrid_primary -> hybrid_offline_fallback -> fts_fallback`.
- **Hard `local_only` Privacy Routing**: Memories marked `local_only=True` and searches using `mode="local"` stay strictly on the local CPU fallback table and `FTS5`, never touching cloud embedding or consolidation APIs.
- **Markdown/JSONL SoT & Rebuildable SQLite Index**: All authoritative records live in `vault/` (with optional Git auto-commits). `cache/memory.db` can be deleted and deterministically rebuilt with `memloom rebuild`.
- **Ordered Cross-Process Locks & Safety Guardrails**: Four-level reentrant cross-process lock hierarchy (`tick -> maintenance -> vault -> db`, supporting Windows `msvcrt` and POSIX `fcntl`), secret scanning/redaction on write, explicit `untrusted_memory` vs `procedural_rule` trust labeling on retrieval, strict JSON Schema validation for sleep consolidation, adaptive batch-size degradation with structured diagnostics on upstream HTTP 524/5xx timeouts or schema validation errors (while preserving zero-retry anti-double-billing protection on ambiguous timeouts), and mandatory `review_queue` approval for high-risk mutations.
- **Local Loopback Web Console (`memloom web`)**: Zero-dependency Python standard-library Web UI sharing `agent_memory.config_wizard` for visual configuration (presets, write-only `.env` secrets, dry-run preview, connectivity probes), memory browsing (`hybrid` / `local` / `fts` with scope/archived/expired filters, `local_only` & `procedural_rule` badges, detail view, and `pin`/`unpin`/`archive`/`unarchive` actions), review queue approvals, and live `status`/`doctor`/circuit-breaker health diagnostics. Strictly enforces loopback-only binding, `Host`/`Origin` allowlisting, and per-session CSRF tokens.
- **Schema Migrations**: Versioned database schema evolution with savepoint rollback and automatic compatibility checks via `memloom init` and `memloom doctor`.
- **Cold-Zone Soft Archival & Low-Maintenance Operations**: Time/hit-based soft archival (`pin` / `unpin` / `archive` / `unarchive` / `archive-cold`), orphan vector-table garbage collection (`gc-vectors`), dead-letter requeuing (`requeue-dead-letters`), and power-aware maintenance (`maintain` with `git gc`, WAL checkpoint, and guarded `VACUUM`).
- **Scope & Validity Filtering**: Optional workspace/project `scope` filtering with exact-match boosting and strict isolation (`--strict-scope`), plus temporal validity filtering (`--include-expired` / `--as-of`).
- **Portable Sanitized Export / Import**: Cross-OS `.zip` or directory bundles (`memloom export` / `memloom import --dry-run`) that verify checksums, sanitize host paths, and exclude `local_only` items by default.
- **Chinese & English Friendly Hybrid Retrieval**: `jieba` tokenization + dual FTS5 indexes + item-level RRF fusion with `max_chunks_per_item` and automatic `token_budget` trimming.
- **Optional Offline Session Importers**: Standalone scripts in [`contrib/importers/`](contrib/importers/README.md) extract, redact, TF-IDF cluster-pack, and deduplicate local coding session histories without coupling to the core MCP server.

## Architecture

```mermaid
flowchart LR
    A["MCP Clients / CLI / Local Web UI"] --> B["memloom (MCP stdio / CLI / Loopback Web)"]
    B --> C["Security Guard (redact / block)"]
    C --> D["vault/ (Markdown + JSONL SoT)"]
    D --> E["SQLite Index (rebuildable)"]
    E --> F["FTS5 (jieba + trigram)"]
    E --> G["vec_primary (cloud)"]
    E --> H["vec_offline_fallback (CPU ONNX)"]
    B --> I["Sleep Consolidator (LLM + JSON Schema)"]
    I --> J["review_queue (human approval)"]
    I --> D
```

## Installation

Requires Python 3.12+.

```bash
# Core engine (CLI + MCP server + FTS5 + cloud OpenAI-compatible embeddings)
pip install -e .

# Optional local CPU int8 offline fallback (strictly CPUExecutionProvider)
pip install -e ".[offline-cpu]"

# Optional multi-frame zstd support for contrib/importers
pip install -e ".[importers]"

# Development & test dependencies
pip install -e ".[dev]"
```

The CLI installs both `memloom` and the backward-compatible alias `agent-memory`. The internal Python package name remains `agent_memory`.

## Quick Start

1. Configure your embedding and sleep-consolidation endpoints with the built-in wizard (writes `config.toml` and `.env` atomically inside `MEMLOOM_HOME`, defaulting to `~/.memloom`; `AGENT_MEMORY_HOME` is also supported as a legacy alias):

   ```bash
   # Interactive setup wizard (alias: `memloom setup`)
   memloom configure

   # Inspect effective settings and masked secret status (read-only)
   memloom configure --show

   # Non-interactive preview / apply (reads keys from env vars to avoid shell history leaks)
   memloom configure --non-interactive \
     --embed-preset openai --embed-key-from-env OPENAI_API_KEY \
     --consolidate-preset deepseek --consolidate-key-from-env DEEPSEEK_API_KEY \
     --dry-run
   ```

   Leaving API keys empty is supported (writes queue cloud embeddings and search degrades cleanly to local CPU fallback or FTS5). You can also copy `config.example.toml` and `.env.example` manually, or manage configuration, memories, review proposals, and diagnostics visually in the local loopback Web console (which reuses the same `agent_memory.config_wizard` presets, validation, lossless writes, and connectivity probes):

   ```bash
   memloom web --host 127.0.0.1 --port 8765
   ```

2. Initialize the vault, local Git repo, and SQLite schema:

   ```bash
   memloom init
   memloom status
   ```

3. Write and search memories:

   ```bash
   memloom write "SQLite WAL requires busy_timeout to handle concurrent writers." --title "WAL timeout" --tags sqlite wal
   memloom search "SQLite concurrent lock" --mode hybrid
   ```

   For sensitive local notes that must never leave your machine:

   ```bash
   memloom write "Internal local workstation note" --local-only --scope project:demo
   memloom search "workstation" --mode local --scope project:demo
   ```

## Common CLI Commands

| Command | Description |
| --- | --- |
| `memloom configure` (`setup`) | Interactive or `--non-interactive` wizard for endpoints & API keys (`--show`, `--dry-run`, `--test`, `--json`) |
| `memloom web` | Launch the local loopback Web console (`--host 127.0.0.1`, `--port 8765`, `--no-browser`) for configuration, memory browsing, approvals, and health diagnostics |
| `memloom init` | Initialize `vault/` directories, local Git repo, and SQLite schema |
| `memloom write` | Write a memory entry (`--layer`, `--title`, `--tags`, `--local-only`, `--pinned`, `--scope`, `--no-embed`) |
| `memloom search` | Search memories (`--mode hybrid\|local\|fts`, `--top-k`, `--budget`, `--scope`, `--strict-scope`, `--include-archived`, `--include-expired`, `--as-of`) |
| `memloom get <id>` | Fetch a memory item and provenance by ID |
| `memloom embed` | Drain queued `pending_embed` tasks |
| `memloom consolidate` | Run sleep consolidation on pending inbox items |
| `memloom tick` | Run a short-lived single-instance maintenance tick |
| `memloom rebuild` | Deterministically rebuild `cache/memory.db` from `vault/` |
| `memloom status` | Show backlog, vector coverage, review counts, and power state |
| `memloom doctor` | Run read-only integrity, schema, WAL, Git, and dead-letter health checks |
| `memloom requeue-dead-letters` | Reset dead-lettered `pending_embed` entries for retry |
| `memloom review` | List, approve, or reject `review_queue` proposals |
| `memloom archive-cold` | Soft-archive stale, low-hit cold memories (`--dry-run` supported) |
| `memloom pin / unpin / archive / unarchive <id>` | Manage per-item cold-zone lifecycle state |
| `memloom gc-vectors` | Inspect and safely drop orphan vector tables (`--dry-run` supported) |
| `memloom maintain` | Run anti-bloat maintenance (`git gc`, WAL checkpoint, guarded `VACUUM`, `--dry-run`) |
| `memloom import-memory-md` | Idempotently import sections from a Markdown notes file |
| `memloom export <output>` | Export a sanitized portable bundle (`.zip` or directory; excludes `local_only` by default) |
| `memloom import <input>` | Verify checksums and idempotently import a portable bundle (`--dry-run` supported) |

## MCP Integration

Add the stdio server to any MCP-compatible host client configuration:

```json
{
  "mcpServers": {
    "memloom": {
      "command": "python",
      "args": ["-m", "agent_memory.mcp_server"],
      "env": {
        "MEMLOOM_HOME": "/path/to/memloom-home"
      }
    }
  }
}
```

Exposed MCP tools (6):

- `memory_write`
- `memory_search`
- `memory_get`
- `memory_consolidate`
- `memory_review_list`
- `memory_status`

## Windows Scheduled Tick

On Windows, register an interactive short-lived 10-minute maintenance task (zero resident RAM):

```powershell
pwsh -NoProfile -File scripts\register_task.ps1
# To remove:
pwsh -NoProfile -File scripts\unregister_task.ps1
```

If `-RootDir` is omitted, `register_task.ps1` resolves `$env:MEMLOOM_HOME`, then `$env:AGENT_MEMORY_HOME`, and finally the parent directory of `scripts/`.

## Platform Boundaries

- **Power & Idle Detection (`power.py`)**: Native AC/battery and user-idle probing uses Windows APIs. On Linux and macOS, power probing gracefully degrades (reporting unknown/AC-safe defaults) without crashing.
- **CPU-Only Fallback**: The optional `[offline-cpu]` backend is strictly locked to `CPUExecutionProvider` to prevent waking discrete GPUs.

## Offline CPU Embedding Reference Benchmark

Single-machine laptop CPU small-sample Chinese reference benchmark (x86-64 mobile CPU, ONNX `CPUExecutionProvider`, 0 MiB discrete GPU allocation):

| Model | Quant / Dim | Disk Size | Cold Load | Single Latency | 100-Item Batch | Peak RSS | ZH Synonym Top-1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bge-small-zh-v1.5` | int8 / 512 | 23.3 MB | 0.19 s | 1.5 ms | 0.10 s | 171 MB | 6/6 |
| `Qwen3-Embedding-0.6B` | q4 / 1024 | 882.7 MB | 1.96 s | 59.3 ms | 7.30 s | 1485 MB | 6/6 |

Default offline fallback uses `bge-small-zh-v1.5` int8 (~38x smaller, ~40x faster per query, ~8.7x lower peak RSS on that reference run).

## Running Tests

```bash
pytest
```

To also run the real local ONNX CPU fallback integration test, set `MEMLOOM_TEST_MODEL_DIR` to a local `bge-small-zh-v1.5` ONNX directory. When unset, that test is skipped automatically.

## License

[MIT](LICENSE)
