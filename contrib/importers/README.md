# Optional Session Importers & Deduplication Tools

These standalone scripts convert local AI coding assistant session logs into distilled, deduplicated atomic memories. They are completely decoupled from the core `memloom` MCP server and keep `vault/` and source session stores strictly read-only.

All three scripts apply `agent_memory.security.scan_and_guard(..., mode="redact")` before persisting extracted transcripts, before outbound LLM requests, and before writing final artifacts.

## Optional Dependencies

For multi-frame `zstd` session extraction, install the optional extra:

```bash
pip install "memloom[importers]"
```

## Scripts

| Script | Purpose |
| --- | --- |
| `extract_multi_sessions.py` | Offline read-only extractor for SQLite, JSONL, and multi-frame zstd session logs. Outputs `{out_dir}/{source}/extracted.jsonl` and `sessions_index.json`. |
| `distill_packed.py` | Clusters extracted sessions by directory affinity and bag-of-words TF-IDF cosine similarity, packs them into concise batches, and calls an OpenAI-compatible chat endpoint to extract atomic memories. Supports `--dry-run` and checkpoint resume. |
| `dedup_joint_memories.py` | Runs two-stage topic normalization and lossless semantic deduplication across candidate memories against an optional `vault/` directory and `--existing-jsonl` baselines. Supports custom `--seed-topics-file`, budget gates, and checkpoint resume. |

## Usage Examples

### 1. Extract local sessions (offline, zero API cost)

```bash
python contrib/importers/extract_multi_sessions.py \
  --sources sqlite,jsonl,zstd \
  --sqlite-db /path/to/sessions.sqlite \
  --jsonl-dir /path/to/projects \
  --zstd-dir /path/to/zstd_sessions \
  --exclude-dir-regex "(?i)(^|[\\/])(tmp|scratch|sandbox)([\\/]|$)" \
  --out-dir ./cache/importers
```

Missing source paths are skipped with a friendly log message.

### 2. Preview TF-IDF packing (`--dry-run`)

```bash
python contrib/importers/distill_packed.py \
  --in-dir ./cache/importers \
  --sources sqlite,jsonl,zstd \
  --stop-dir /path/to/workspace-root \
  --dry-run
```

Remove `--dry-run` (with `MEMORY_CONSOLIDATE_API_KEY` and `--api-base` / `--model` configured via CLI, `.env`, or `config.toml`) to run distillation.

### 3. Topic normalization & semantic deduplication

```bash
python contrib/importers/dedup_joint_memories.py \
  --input-jsonl ./cache/importers/all_memories.jsonl \
  --vault-dir ./vault \
  --existing-jsonl ./cache/importers/baseline_deduped.jsonl \
  --seed-topics-file ./my_topics.md \
  --out-dir ./cache/importers/dedup \
  --api-base https://api.openai.com/v1 \
  --model gpt-4o-mini
```

## Privacy & Safety Notes

- Never commit `cache/`, `vault/`, `.env`, extracted transcripts, distilled outputs, or raw session IDs.
- `extract_multi_sessions.py` deterministically pseudonymizes `session_id` (`sess_<hash>`), `directory` (`dir_<hash>`), and `source_file` (`file_<hash><ext>`), and redacts secrets from titles and transcripts before writing both `extracted.jsonl` and `sessions_index.json`.
- `distill_packed.py` omits raw `session_id` and `directory` fields from outbound LLM prompts (mapping short tags `[S#]` back to provenance locally) and redacts outbound prompts, LLM responses, checkpoints, and reports.
- All outbound API endpoints must be `http://` or `https://` URLs with no embedded userinfo, query string, or fragment, paired with a non-empty API key loaded from `MEMORY_CONSOLIDATE_API_KEY`.
- If a model emits hidden reasoning tokens on your provider, account for extra `completion_tokens` when sizing `--budget-limit`.
