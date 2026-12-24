"""Two-stage topic normalization & lossless semantic deduplication for candidate memories.

Input (read-only):  --input-jsonl (JSONL of candidate memories -> N0001..N####)
Compared against:   optional --vault-dir (semantic/facts.jsonl + episodic/*.jsonl)
                    and zero or more --existing-jsonl reference files.
Outputs:            <out-dir>/{dedup_plan.json, dedup_stage2_checkpoint.jsonl,
                    deduped_memories.jsonl, dedup_report.md, run_stats.json}

Resumable: Stage 1 batches and Stage 2 slice/merge jobs are cached; reruns skip completed work.
Redaction: payloads are passed through scan_and_guard(mode="redact") before outbound calls,
before checkpoint writes, and before final artifact writes.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
from openai import OpenAI

try:
    from agent_memory.security import scan_and_guard
except ImportError:
    _SRC_DIR = Path(__file__).resolve().parents[2] / "src"
    if str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))
    from agent_memory.security import scan_and_guard  # noqa: E402

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_API_BASE = "https://api.openai.com/v1"
DEFAULT_PRICE_IN_PER_MTOK = 0.15
DEFAULT_PRICE_OUT_PER_MTOK = 0.60

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,}|[\u4e00-\u9fff]{2,}")

DEFAULT_SEED_TOPICS = """\
Reference topic vocabulary (reuse when fitting; introduce a concise kebab-case slug only when needed, keeping ~15-35 topics total):
- `memloom-core` : Shared memory hub architecture, vector/FTS indexing, consolidation, vault layout
- `agent-workflows` : Multi-agent rules, delegation patterns, handoff conventions
- `mcp-integrations` : MCP servers, tool schemas, stdio/HTTP transport setup
- `cli-tooling` : Terminal tools, editor plugins, local developer utilities
- `shell-and-encoding` : Shell portability, PowerShell/Bash quirks, UTF-8/BOM/CRLF, process management
- `networking-and-proxy` : Proxies, DNS, ports, TLS, mirrors, and connectivity troubleshooting
- `storage-and-backups` : Object storage, disk usage, cold archives, snapshot/restore workflows
- `python-engineering` : Virtualenvs, packaging, library gotchas, async/concurrency, typing
- `testing-and-ci` : Unit/integration tests, fixtures, CI pipelines, linting, static checks
- `docs-and-publishing` : Markdown, PDF, LaTeX, slides, diagrams, documentation workflows
- `security-and-privacy` : Secret scanning, redaction, access control, local-only data routing
- `database-and-sql` : SQLite, WAL, schema migrations, indexing, query tuning
- `performance-tuning` : Latency, memory/RSS budgets, caching, CPU-only inference
- `user-preferences` : Communication style, formatting expectations, review habits
- `misc-tools-env` : Other general development environment tips and conventions
"""


def build_cluster_prompt(seed_topics: str) -> str:
    return f"""\
You are a topic normalizer for a shared cross-agent memory vault.
Assign each candidate memory (ID `N####`) to exactly ONE concise kebab-case topic slug.

{seed_topics.strip()}

Rules:
1. Every candidate ID `N####` in the batch must appear exactly once.
2. Prefer the reference vocabulary above; only create a new stable kebab-case slug when needed.
3. Output valid JSON only:
{{
  "assignments": {{
    "N0001": "memloom-core",
    "N0002": "shell-and-encoding"
  }}
}}
"""


DEDUP_TOPIC_SYSTEM_PROMPT = """\
You are a lossless semantic deduplicator for a shared cross-agent memory vault.
You receive candidate memories (`candidates`) grouped under one topic slug and optional existing entries (`existing_refs`).

Tasks:
1. Merge duplicate or complementary candidates into one self-contained atomic fact, retaining exact paths, ports, versions, numbers, error codes, root causes, and workarounds. Record all merged IDs in `merged_from`.
2. If a candidate is already fully covered by `existing_refs`, put it in `dropped_existing_overlap` with `ref_id` and a short `reason`. If it updates or corrects an existing entry, keep it and set `supersedes_ref`.
3. Put purely ephemeral noise with no cross-session reuse value into `dropped_low_value`.
4. Never copy wording from `existing_refs` to embellish candidates, and never include credentials (API keys, tokens, cookies, passwords).
5. Ensure every candidate ID appears in `kept[*].merged_from`, `dropped_existing_overlap`, or `dropped_low_value`.

Output valid JSON only:
{
  "kept": [
    {
      "topic_slug": "topic-slug",
      "title": "short title",
      "claim": "self-contained fact or decision",
      "layer": "episodic",
      "confidence": 0.9,
      "tags": ["tag1", "tag2"],
      "merged_from": ["N0001", "N0012"],
      "supersedes_ref": null
    }
  ],
  "dropped_existing_overlap": [
    {"id": "N0005", "ref_id": "existing_ref_id", "reason": "short reason"}
  ],
  "dropped_low_value": [
    {"id": "N0009", "reason": "short reason"}
  ]
}
"""

MERGE2_SYSTEM_PROMPT = """\
You are a secondary cross-slice merger for already-refined memories under one topic.
Merge only entries that clearly describe the same fact, gotcha, or configuration. Do not drop entries, change topics, or invent facts.
Rules:
1. A merged entry's `merged_from` must be the union of its sources' `merged_from`.
2. Every input candidate ID inside `merged_from` must appear in at least one output entry.
3. Never include credentials.

Output valid JSON only:
{
  "kept": [
    {"title": "...", "claim": "...", "merged_from": ["N0001", "N0002"], "supersedes_ref": null}
  ]
}
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_default_root() -> Path:
    env_home = (
        os.environ.get("MEMLOOM_HOME", "").strip()
        or os.environ.get("AGENT_MEMORY_HOME", "").strip()
    )
    if env_home:
        return Path(env_home).resolve()
    return Path.cwd()


def validate_api_base_url(api_base: str) -> tuple[bool, str]:
    base = (api_base or "").strip()
    parsed = urlparse(base)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False, f"Invalid API base URL (expected http:// or https:// with host): {sanitize_url_for_log(base)!r}"
    if parsed.username is not None or parsed.password is not None:
        return False, "API base URL must not contain embedded userinfo/credentials"
    if parsed.query:
        return False, "API base URL must not contain query parameters"
    if parsed.fragment:
        return False, "API base URL must not contain URL fragments"
    return True, ""


def sanitize_url_for_log(api_base: str) -> str:
    parsed = urlparse((api_base or "").strip())
    if not parsed.scheme or not parsed.hostname:
        return "<invalid-url>"
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{parsed.hostname}{port}{parsed.path}"


def validate_api_config(api_base: str, api_key: str) -> tuple[bool, str]:
    base = (api_base or "").strip()
    key = (api_key or "").strip()
    if not key:
        return False, "API key is empty (set MEMORY_CONSOLIDATE_API_KEY)"
    ok_url, url_err = validate_api_base_url(base)
    if not ok_url:
        return False, url_err
    return True, ""


def load_seed_topics(seed_topics_file: Path | None) -> str:
    if seed_topics_file is None:
        return DEFAULT_SEED_TOPICS
    text = seed_topics_file.read_text(encoding="utf-8").strip()
    if not text:
        return DEFAULT_SEED_TOPICS
    return text


def load_llm_settings(
    root_dir: Path,
    *,
    api_base_override: str | None = None,
    model_override: str | None = None,
) -> tuple[str, str, str, float]:
    env_path = root_dir / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    api_base = (api_base_override or os.environ.get("MEMORY_CONSOLIDATE_API_BASE", "")).strip()
    api_key = os.environ.get("MEMORY_CONSOLIDATE_API_KEY", "").strip()
    model_id = (model_override or os.environ.get("MEMORY_CONSOLIDATE_MODEL", "")).strip()
    timeout_s = 300.0
    config_path = root_dir / "config.toml"
    if config_path.exists():
        with config_path.open("rb") as f:
            cfg = tomllib.load(f)
        cons = cfg.get("consolidator", {})
        api_base = api_base or str(cons.get("api_base", DEFAULT_API_BASE)).strip()
        model_id = model_id or str(cons.get("model_id", DEFAULT_MODEL)).strip()
        timeout_s = max(300.0, float(cons.get("timeout_s", 60.0)))
    return api_base or DEFAULT_API_BASE, api_key, model_id or DEFAULT_MODEL, timeout_s


def parse_llm_json(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    m = _JSON_FENCE_RE.search(raw)
    if m:
        return json.loads(m.group(1))
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(raw[start : end + 1])
    raise ValueError("LLM output did not contain valid JSON")


def redact_text(text: str) -> str:
    return scan_and_guard(text, mode="redact").sanitized_text


class TokenLedger:
    """Thread-safe token and cost accumulator."""

    def __init__(
        self,
        price_in_per_mtok: float = DEFAULT_PRICE_IN_PER_MTOK,
        price_out_per_mtok: float = DEFAULT_PRICE_OUT_PER_MTOK,
    ) -> None:
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.price_in_per_mtok = price_in_per_mtok
        self.price_out_per_mtok = price_out_per_mtok

    def add(self, u: dict[str, int]) -> None:
        with self._lock:
            self.prompt_tokens += u["prompt_tokens"]
            self.completion_tokens += u["completion_tokens"]
            self.calls += 1

    @property
    def est_cost(self) -> float:
        return (
            self.prompt_tokens / 1_000_000 * self.price_in_per_mtok
            + self.completion_tokens / 1_000_000 * self.price_out_per_mtok
        )


def call_json_llm(
    client: OpenAI,
    model_id: str,
    system_prompt: str,
    user_content: str,
    ledger: TokenLedger,
    max_retries: int = 5,
) -> dict[str, Any]:
    # Redact outbound payload before external API request.
    outbound = redact_text(user_content)
    last_err = ""
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model_id,
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": outbound},
                ],
            )
            raw = (resp.choices[0].message.content or "").strip()
            parsed = parse_llm_json(raw)
            usage = resp.usage
            ledger.add(
                {
                    "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                }
            )
            safe_str = redact_text(json.dumps(parsed, ensure_ascii=False))
            return json.loads(safe_str)
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(2.0 * (2**attempt))
    raise RuntimeError(f"LLM failed after retries: {last_err}")


def normalize_slug(v: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", (v or "").strip().lower()).strip("-") or "misc-tools-env"


def load_candidates(input_jsonl: Path) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    if not input_jsonl.exists():
        return candidates
    with input_jsonl.open("r", encoding="utf-8") as f:
        idx = 0
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            o = json.loads(ln)
            idx += 1
            candidates.append(
                {
                    "id": f"N{idx:04d}",
                    "mem_id": str(o.get("mem_id", "")),
                    "sources": sorted({str(s) for s in (o.get("sources") or [])}),
                    "session_ids": sorted({str(s) for s in (o.get("source_session_ids") or [])}),
                    "hint_topic": str(o.get("topic_slug", "")).strip(),
                    "title": str(o.get("title", "")).strip(),
                    "claim": str(o.get("claim", "")).strip(),
                    "layer": str(o.get("layer", "episodic")).strip() or "episodic",
                    "confidence": float(o.get("confidence") or 0.8),
                    "tags": [str(t) for t in (o.get("tags") or [])],
                    "time_range": [str(x) for x in (o.get("time_range") or ["", ""])],
                }
            )
    return candidates


def tokenize_for_overlap(text: str) -> set[str]:
    toks = set()
    for m in _TOKEN_RE.findall((text or "").lower()):
        if len(m) >= 2:
            toks.add(m)
            if "\u4e00" <= m[0] <= "\u9fff" and len(m) > 2:
                for i in range(len(m) - 1):
                    toks.add(m[i : i + 2])
    return toks


def load_existing_refs(
    *,
    vault_dir: Path | None = None,
    existing_jsonls: Sequence[Path] = (),
) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []

    if vault_dir is not None and vault_dir.exists():
        sem = vault_dir / "semantic" / "facts.jsonl"
        if sem.exists():
            with sem.open("r", encoding="utf-8", errors="replace") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        o = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    if o.get("status") == "superseded":
                        continue
                    ref_id = str(o.get("fact_id") or o.get("id") or "")
                    title = str(o.get("title") or o.get("l0_summary") or "")
                    body = str(o.get("l0_summary") or "") + " " + " ".join(o.get("l1_points") or [])
                    if not body.strip():
                        body = str(o.get("content") or "")
                    refs.append(
                        {
                            "ref_id": f"vault:{ref_id}",
                            "topic": str(o.get("topic_slug") or ""),
                            "title": title[:120],
                            "claim": body.strip()[:420],
                            "tokens": tokenize_for_overlap(title + " " + body),
                        }
                    )

        epi_dir = vault_dir / "episodic"
        if epi_dir.exists():
            for p in sorted(epi_dir.glob("*.jsonl")):
                with p.open("r", encoding="utf-8", errors="replace") as f:
                    for ln in f:
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            o = json.loads(ln)
                        except json.JSONDecodeError:
                            continue
                        ref_id = str(o.get("event_id") or o.get("id") or "")
                        title = str(o.get("title") or "")
                        body = str(o.get("content") or "")
                        refs.append(
                            {
                                "ref_id": f"vault:{ref_id}",
                                "topic": str(o.get("topic_slug") or ""),
                                "title": title[:120],
                                "claim": body.strip()[:420],
                                "tokens": tokenize_for_overlap(title + " " + body),
                            }
                        )

    for ext_idx, ext_path in enumerate(existing_jsonls, 1):
        if not ext_path.exists():
            print(f"[skip] --existing-jsonl not found: {ext_path}")
            continue
        label = ext_path.stem or f"ext{ext_idx}"
        with ext_path.open("r", encoding="utf-8", errors="replace") as f:
            for row_i, ln in enumerate(f, 1):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    o = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                did = str(o.get("dedup_id") or o.get("id") or f"r{row_i}")
                title = str(o.get("title") or "")
                claim = str(o.get("claim") or o.get("content") or "")
                topic = str(o.get("topic_slug") or "")
                refs.append(
                    {
                        "ref_id": f"existing:{label}:{did}",
                        "topic": topic,
                        "title": title[:120],
                        "claim": claim.strip()[:420],
                        "tokens": tokenize_for_overlap(topic + " " + title + " " + claim),
                    }
                )
    return refs


def select_relevant_refs(
    bucket: list[dict[str, Any]],
    all_refs: list[dict[str, Any]],
    slug: str,
    max_refs: int = 32,
) -> list[dict[str, Any]]:
    bucket_tokens: set[str] = set()
    for c in bucket:
        bucket_tokens.update(tokenize_for_overlap(c["title"] + " " + c["claim"]))
    if not bucket_tokens:
        return []
    scored: list[tuple[float, dict[str, Any]]] = []
    slug_toks = set(slug.split("-"))
    for ref in all_refs:
        ov = len(bucket_tokens & ref["tokens"])
        topic_bonus = 3.0 if (ref["topic"] and ref["topic"] == slug) else 0.0
        if ref["topic"] and (set(ref["topic"].split("-")) & slug_toks):
            topic_bonus += 1.0
        score = ov + topic_bonus
        if score >= 3.0:
            scored.append((score, ref))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {"ref_id": r["ref_id"], "title": r["title"], "claim": r["claim"]}
        for _, r in scored[:max_refs]
    ]


def write_jsonl_crlf(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        for rec in records:
            f.write(redact_text(json.dumps(rec, ensure_ascii=False)).replace("\n", " ") + "\r\n")


def append_ckpt(path: Path, rec: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="") as f:
        f.write(redact_text(json.dumps(rec, ensure_ascii=False)).replace("\n", " ") + "\r\n")


def load_ckpt(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if rec.get("status") == "ok" and rec.get("job_id"):
                done[rec["job_id"]] = rec
    return done


def cluster_batch(
    client: OpenAI,
    model_id: str,
    cluster_prompt: str,
    batch: list[dict[str, Any]],
    ledger: TokenLedger,
) -> dict[str, str]:
    lines = []
    for c in batch:
        hint = (c["hint_topic"] or "-")[:30]
        claim_cut = c["claim"][:60].replace("\n", " ")
        lines.append(f"{c['id']} [{','.join(c['sources'])}] hint={hint} | {c['title']} | {claim_cut}")
    parsed = call_json_llm(client, model_id, cluster_prompt, "\n".join(lines), ledger)
    raw_map = parsed.get("assignments") or {}
    out: dict[str, str] = {}
    valid_ids = {c["id"] for c in batch}
    for k, v in raw_map.items():
        if k in valid_ids and isinstance(v, str) and v.strip():
            out[k] = normalize_slug(v)
    for c in batch:
        if c["id"] not in out:
            out[c["id"]] = normalize_slug(c["hint_topic"] or "misc-tools-env")
    return out


def run_stage1(
    client: OpenAI,
    model_id: str,
    cluster_prompt: str,
    candidates: list[dict[str, Any]],
    out_dir: Path,
    ledger: TokenLedger,
    batch_size: int,
    concurrency: int,
    force: bool,
) -> dict[str, str]:
    plan_path = out_dir / "dedup_plan.json"
    id_to_slug: dict[str, str] = {}
    if plan_path.exists() and not force:
        try:
            id_to_slug = json.loads(plan_path.read_text(encoding="utf-8")).get("assignments") or {}
        except (json.JSONDecodeError, OSError):
            id_to_slug = {}
        valid_ids = {c["id"] for c in candidates}
        id_to_slug = {k: v for k, v in id_to_slug.items() if k in valid_ids}

    pending = [c for c in candidates if c["id"] not in id_to_slug]
    print(f"[stage1] candidates={len(candidates)} cached={len(candidates) - len(pending)} pending={len(pending)}")
    if pending:
        bs = max(50, batch_size)
        batches = [pending[i : i + bs] for i in range(0, len(pending), bs)]
        print(f"[stage1] clustering {len(pending)} items in {len(batches)} batches...")
        lock = threading.Lock()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = [pool.submit(cluster_batch, client, model_id, cluster_prompt, b, ledger) for b in batches]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                amap = fut.result()
                with lock:
                    id_to_slug.update(amap)
                    partial = {
                        "generated_at": utc_now_iso(),
                        "model": model_id,
                        "stage1_complete": len(id_to_slug) == len(candidates),
                        "assignments": id_to_slug,
                    }
                    plan_path.write_text(
                        redact_text(json.dumps(partial, ensure_ascii=False, indent=2)),
                        encoding="utf-8",
                    )
                print(f"  [s1 {i}/{len(batches)}] assigned={len(amap)} total_assigned={len(id_to_slug)}")

    topics_map: dict[str, list[str]] = collections.defaultdict(list)
    for cid, slug in id_to_slug.items():
        topics_map[slug].append(cid)
    mem_map = {c["id"]: c["mem_id"] for c in candidates}
    final_plan = {
        "generated_at": utc_now_iso(),
        "model": model_id,
        "total_candidates": len(candidates),
        "topic_count": len(topics_map),
        "topics": {s: sorted(v) for s, v in sorted(topics_map.items(), key=lambda kv: -len(kv[1]))},
        "mem_id_map": mem_map,
        "assignments": id_to_slug,
    }
    plan_path.write_text(
        redact_text(json.dumps(final_plan, ensure_ascii=False, indent=2)),
        encoding="utf-8",
    )
    print(f"[stage1 DONE] topics={len(topics_map)} tok={ledger.prompt_tokens + ledger.completion_tokens:,}")
    return id_to_slug


def dedup_slice(
    client: OpenAI,
    model_id: str,
    job_id: str,
    slug: str,
    bucket: list[dict[str, Any]],
    existing_refs: list[dict[str, Any]],
    cand_by_id: dict[str, dict[str, Any]],
    ledger: TokenLedger,
    refs_cap: int,
) -> dict[str, Any]:
    rel_refs = select_relevant_refs(bucket, existing_refs, slug, max_refs=refs_cap)
    payload = {
        "topic_slug": slug,
        "candidates": [
            {
                "id": c["id"],
                "source": ",".join(c["sources"]),
                "title": c["title"],
                "claim": c["claim"],
                "layer": c["layer"],
                "confidence": c["confidence"],
                "tags": c["tags"],
            }
            for c in bucket
        ],
        "existing_refs": rel_refs,
    }
    parsed = call_json_llm(
        client, model_id, DEDUP_TOPIC_SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False), ledger
    )

    valid_ids = {c["id"] for c in bucket}
    accounted: set[str] = set()
    kept_clean: list[dict[str, Any]] = []
    for item in parsed.get("kept") or []:
        mf = sorted({i for i in (item.get("merged_from") or []) if i in valid_ids})
        if not mf:
            continue
        accounted.update(mf)
        srcs = sorted({s for i in mf for s in cand_by_id[i]["sources"]})
        sids = sorted({s for i in mf for s in cand_by_id[i]["session_ids"]})
        starts = [cand_by_id[i]["time_range"][0] for i in mf if cand_by_id[i]["time_range"][0]]
        ends = [cand_by_id[i]["time_range"][1] for i in mf if cand_by_id[i]["time_range"][1]]
        sup = item.get("supersedes_ref")
        kept_clean.append(
            {
                "topic_slug": slug,
                "title": str(item.get("title") or "").strip() or cand_by_id[mf[0]]["title"],
                "claim": str(item.get("claim") or "").strip(),
                "layer": str(item.get("layer") or "episodic").strip() or "episodic",
                "confidence": float(item.get("confidence") or 0.85),
                "tags": [str(t) for t in (item.get("tags") or [])],
                "merged_from": mf,
                "sources": srcs,
                "source_session_ids": sids,
                "time_range": [min(starts) if starts else "", max(ends) if ends else ""],
                "supersedes_ref": sup if sup else None,
            }
        )

    drop_ov = [d for d in (parsed.get("dropped_existing_overlap") or []) if d.get("id") in valid_ids]
    for d in drop_ov:
        accounted.add(d["id"])
    drop_lv = [d for d in (parsed.get("dropped_low_value") or []) if d.get("id") in valid_ids]
    for d in drop_lv:
        accounted.add(d["id"])

    missing = sorted(valid_ids - accounted)
    for mid in missing:
        c = cand_by_id[mid]
        kept_clean.append(
            {
                "topic_slug": slug,
                "title": c["title"],
                "claim": c["claim"],
                "layer": c["layer"],
                "confidence": c["confidence"],
                "tags": c["tags"],
                "merged_from": [mid],
                "sources": list(c["sources"]),
                "source_session_ids": list(c["session_ids"]),
                "time_range": list(c["time_range"]),
                "supersedes_ref": None,
            }
        )

    return {
        "job_id": job_id,
        "kind": "slice",
        "topic_slug": slug,
        "status": "ok",
        "input_count": len(bucket),
        "refs_provided": len(rel_refs),
        "kept": kept_clean,
        "dropped_existing_overlap": drop_ov,
        "dropped_low_value": drop_lv,
        "missing_recovered": len(missing),
    }


def merge2_batch(
    client: OpenAI,
    model_id: str,
    job_id: str,
    slug: str,
    entries: list[dict[str, Any]],
    ledger: TokenLedger,
) -> dict[str, Any]:
    eid_map = {f"E{k + 1:02d}": e for k, e in enumerate(entries)}
    all_in_ids: set[str] = set()
    payload_entries = []
    for eid, e in eid_map.items():
        all_in_ids.update(e["merged_from"])
        payload_entries.append(
            {
                "eid": eid,
                "title": e["title"],
                "claim": e["claim"],
                "merged_from": e["merged_from"],
                "supersedes_ref": e.get("supersedes_ref"),
            }
        )
    payload = {"topic_slug": slug, "entries": payload_entries}
    parsed = call_json_llm(
        client, model_id, MERGE2_SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False), ledger
    )

    def norm_sup(x: Any) -> list[str]:
        if not x:
            return []
        if isinstance(x, str):
            return [x]
        return [str(i) for i in x if i]

    covered: set[str] = set()
    kept_out: list[dict[str, Any]] = []
    for item in parsed.get("kept") or []:
        mf = sorted({i for i in (item.get("merged_from") or []) if i in all_in_ids})
        if not mf:
            continue
        covered.update(mf)
        src_entries = [e for e in eid_map.values() if set(e["merged_from"]) & set(mf)]
        sups = sorted({s for e in src_entries for s in norm_sup(e.get("supersedes_ref"))}
                      | set(norm_sup(item.get("supersedes_ref"))))
        kept_out.append(
            {
                "topic_slug": slug,
                "title": str(item.get("title") or "").strip() or src_entries[0]["title"],
                "claim": str(item.get("claim") or "").strip(),
                "layer": src_entries[0].get("layer", "episodic"),
                "confidence": max(float(e.get("confidence", 0.85)) for e in src_entries),
                "tags": sorted({t for e in src_entries for t in e.get("tags", [])}),
                "merged_from": mf,
                "sources": sorted({s for e in src_entries for s in e.get("sources", [])}),
                "source_session_ids": sorted({s for e in src_entries for s in e.get("source_session_ids", [])}),
                "time_range": [
                    min([e["time_range"][0] for e in src_entries if e.get("time_range", ["", ""])[0]] or [""]),
                    max([e["time_range"][1] for e in src_entries if e.get("time_range", ["", ""])[1]] or [""]),
                ],
                "supersedes_ref": sups if sups else None,
            }
        )

    missing = sorted(all_in_ids - covered)
    recovered_ids: set[str] = set()
    for mid in missing:
        if mid in recovered_ids:
            continue
        for e in entries:
            if mid in e["merged_from"]:
                kept_out.append(dict(e))
                recovered_ids.update(e["merged_from"])
                break

    kept_out.sort(key=lambda x: x["merged_from"][0])
    return {
        "job_id": job_id,
        "kind": "merge2",
        "topic_slug": slug,
        "status": "ok",
        "input_count": len(entries),
        "kept": kept_out,
        "missing_recovered": len(missing),
    }


def _write_stats(stats_path: Path, ledger: TokenLedger, t0: float, extra: dict[str, Any]) -> None:
    stats_path.write_text(
        json.dumps(
            {
                "updated_at": utc_now_iso(),
                "elapsed_s": round(time.monotonic() - t0, 1),
                "calls": ledger.calls,
                "prompt_tokens": ledger.prompt_tokens,
                "completion_tokens": ledger.completion_tokens,
                "est_cost": round(ledger.est_cost, 4),
                **extra,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _write_report(
    report_path: Path,
    model_id: str,
    t0: float,
    ledger: TokenLedger,
    candidates: list[dict[str, Any]],
    topics_map: dict[str, list[str]],
    all_kept: list[dict[str, Any]],
    all_drop_ov: list[dict[str, Any]],
    all_drop_lv: list[dict[str, Any]],
    done_jobs: dict[str, dict[str, Any]],
    jobs: list,
    m2_jobs: list,
) -> None:
    by_topic: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for item in all_kept:
        by_topic[item["topic_slug"]].append(item)

    merged_multi = sum(1 for x in all_kept if len(x.get("merged_from") or []) > 1)
    cross_source = sum(1 for x in all_kept if len(x.get("sources") or []) > 1)
    dup_vault = sum(1 for d in all_drop_ov if str(d.get("ref_id", "")).startswith("vault:"))
    dup_existing = sum(1 for d in all_drop_ov if str(d.get("ref_id", "")).startswith("existing:"))
    n_slice_done = sum(1 for k in done_jobs if k.startswith("s2:"))
    n_m2_done = sum(1 for k in done_jobs if k.startswith("m2:"))

    lines = [
        "# Topic Normalization & Lossless Semantic Deduplication Report",
        "",
        f"- Generated at: {utc_now_iso()}",
        f"- Model: `{model_id}` | Elapsed: `{time.monotonic() - t0:.0f}s`",
        f"- Tokens: `{ledger.prompt_tokens + ledger.completion_tokens:,}` (prompt `{ledger.prompt_tokens:,}` + completion `{ledger.completion_tokens:,}`, calls `{ledger.calls}`) | Est. cost: `{ledger.est_cost:.4f}`",
        f"- Input candidates: **`{len(candidates)}`** (N0001..N{len(candidates):04d})",
        f"- Normalized topics: **`{len(by_topic)}`**",
        f"- Kept after dedup: **`{len(all_kept)}`** (merged `{merged_multi}`, cross-source `{cross_source}`)",
        f"- Dropped (existing overlap): **`{len(all_drop_ov)}`** (vault `{dup_vault}`, external `{dup_existing}`)",
        f"- Dropped (low value): **`{len(all_drop_lv)}`**",
        f"- Stage 2 jobs: slice `{n_slice_done}/{len(jobs)}` + merge2 `{n_m2_done}/{len(m2_jobs)}`",
        "",
        "## Topics Overview",
        "",
        "| Topic slug | Input | Kept | Merged | Cross-source |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for slug in sorted(by_topic, key=lambda s: -len(topics_map.get(s, []))):
        items = by_topic[slug]
        mm = sum(1 for x in items if len(x.get("merged_from") or []) > 1)
        cs_n = sum(1 for x in items if len(x.get("sources") or []) > 1)
        lines.append(f"| `{slug}` | {len(topics_map.get(slug, []))} | {len(items)} | {mm} | {cs_n} |")

    lines += ["", "## Dropped (Existing Overlap)", ""]
    if all_drop_ov:
        lines += ["| Candidate | Matched Ref | Reason |", "| --- | --- | --- |"]
        for d in all_drop_ov:
            reason = str(d.get("reason", "")).replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")
            lines.append(f"| `{d.get('id')}` | `{d.get('ref_id')}` | {reason} |")
    else:
        lines.append("(none)")

    lines += ["", "## Dropped (Low Value)", ""]
    if all_drop_lv:
        lines += ["| Candidate | Reason |", "| --- | --- |"]
        for d in all_drop_lv:
            reason = str(d.get("reason", "")).replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")
            lines.append(f"| `{d.get('id')}` | {reason} |")
    else:
        lines.append("(none)")

    lines += ["", "## Kept Memories (By Topic)", ""]
    for slug in sorted(by_topic):
        lines.append(f"### `{slug}` ({len(by_topic[slug])})")
        lines.append("")
        for item in by_topic[slug]:
            srcs = ",".join(item.get("sources") or [])
            mf = ",".join(item.get("merged_from") or [])
            sup = item.get("supersedes_ref")
            sup_s = f" | supersedes `{sup}`" if sup else ""
            lines.append(
                f"- **{item['title']}** (`{srcs}`, conf={item.get('confidence')}, from `{mf}`{sup_s}): {item['claim']}"
            )
        lines.append("")

    text = "\r\n".join(lines)
    report_path.write_text(redact_text(text), encoding="utf-8", newline="")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Two-stage topic normalization and lossless semantic deduplication."
    )
    parser.add_argument("--root", type=Path, default=None, help="Root dir for .env / config.toml / default vault")
    parser.add_argument("--input-jsonl", type=Path, default=None, help="Candidate memories JSONL path")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--vault-dir", type=Path, default=None, help="Optional vault/ dir for overlap comparison")
    parser.add_argument(
        "--existing-jsonl",
        action="append",
        type=Path,
        default=[],
        help="Optional existing deduped memories JSONL for overlap comparison (repeatable)",
    )
    parser.add_argument("--seed-topics-file", type=Path, default=None, help="Optional custom seed topics file")
    parser.add_argument("--api-base", default=None, help="OpenAI-compatible API base URL")
    parser.add_argument("--model", default=None, help="Model ID override")
    parser.add_argument("--price-in-per-mtok", type=float, default=DEFAULT_PRICE_IN_PER_MTOK)
    parser.add_argument("--price-out-per-mtok", type=float, default=DEFAULT_PRICE_OUT_PER_MTOK)
    parser.add_argument("--stage", choices=["1", "2", "all"], default="all")
    parser.add_argument("--cluster-batch-size", type=int, default=280)
    parser.add_argument("--dedup-chunk-size", type=int, default=28)
    parser.add_argument("--m2-chunk-size", type=int, default=25)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--refs-cap", type=int, default=32)
    parser.add_argument("--budget-limit", type=float, default=4.0)
    parser.add_argument("--force-stage1", action="store_true")
    args = parser.parse_args(argv)

    root_dir = args.root.resolve() if args.root else resolve_default_root()
    input_jsonl = (
        args.input_jsonl.resolve()
        if args.input_jsonl
        else (root_dir / "cache" / "importers" / "all_memories.jsonl")
    )
    out_dir = args.out_dir.resolve() if args.out_dir else (root_dir / "cache" / "importers" / "dedup")
    vault_dir = args.vault_dir.resolve() if args.vault_dir else (root_dir / "vault")

    api_base, api_key, model_id, timeout_s = load_llm_settings(
        root_dir,
        api_base_override=args.api_base,
        model_override=args.model,
    )
    print(f"[config] api_base={sanitize_url_for_log(api_base)} model={model_id} key_loaded={bool(api_key)}")
    ok_cfg, err_msg = validate_api_config(api_base, api_key)
    if not ok_cfg:
        print(f"[error] {err_msg}", file=sys.stderr)
        return 2

    candidates = load_candidates(input_jsonl)
    cand_by_id = {c["id"]: c for c in candidates}
    print(f"[load] candidates={len(candidates)} from {input_jsonl}")
    if not candidates:
        print("[error] no candidates loaded", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "dedup_stage2_checkpoint.jsonl"
    out_jsonl = out_dir / "deduped_memories.jsonl"
    report_path = out_dir / "dedup_report.md"
    stats_path = out_dir / "run_stats.json"

    seed_topics = load_seed_topics(args.seed_topics_file)
    cluster_prompt = build_cluster_prompt(seed_topics)

    client = OpenAI(api_key=api_key, base_url=api_base, timeout=timeout_s)
    ledger = TokenLedger(args.price_in_per_mtok, args.price_out_per_mtok)
    t0 = time.monotonic()

    if args.stage in ("1", "all"):
        id_to_slug = run_stage1(
            client,
            model_id,
            cluster_prompt,
            candidates,
            out_dir,
            ledger,
            args.cluster_batch_size,
            args.concurrency,
            args.force_stage1,
        )
    else:
        plan_path = out_dir / "dedup_plan.json"
        id_to_slug = (json.loads(plan_path.read_text(encoding="utf-8")).get("assignments")) if plan_path.exists() else {}
        id_to_slug = {k: v for k, v in id_to_slug.items() if k in cand_by_id}

    if args.stage == "1":
        _write_stats(stats_path, ledger, t0, extra={"stage": "1-only"})
        print(f"[halt stage1-only] est_cost={ledger.est_cost:.4f}")
        return 0

    topics_map: dict[str, list[str]] = collections.defaultdict(list)
    for cid, slug in id_to_slug.items():
        if cid in cand_by_id:
            topics_map[slug].append(cid)
    cs = max(10, args.dedup_chunk_size)
    n_slices = sum(max(1, (len(ids) + cs - 1) // cs) for ids in topics_map.values())
    n_multi = sum(1 for ids in topics_map.values() if (len(ids) + cs - 1) // cs >= 2)
    est_out_tok_per_slice = 8000
    est_in_tok_per_slice = 14000
    est_m2_out_tok = 5000
    est_s2_out = (n_slices * est_out_tok_per_slice + n_multi * est_m2_out_tok) / 1_000_000 * args.price_out_per_mtok
    est_s2_in = (n_slices * est_in_tok_per_slice) / 1_000_000 * args.price_in_per_mtok
    est_s2 = est_s2_in + est_s2_out
    print(
        f"[budget] stage1_est={ledger.est_cost:.4f} | stage2_est={est_s2:.4f} "
        f"(slices={n_slices}, merge2_topics={n_multi})"
    )
    if est_s2 > args.budget_limit:
        print(
            f"[BUDGET GATE] stage2 estimate {est_s2:.4f} exceeds limit {args.budget_limit:.2f}. "
            "Reduce refs-cap/chunk or raise --budget-limit to proceed.",
            file=sys.stderr,
        )
        _write_stats(stats_path, ledger, t0, extra={"stage": "halted_budget_gate", "stage2_est": round(est_s2, 4)})
        return 5

    existing_refs = load_existing_refs(vault_dir=vault_dir, existing_jsonls=args.existing_jsonl)
    print(f"[refs] existing_refs={len(existing_refs)}")

    jobs: list[tuple[str, str, list[dict[str, Any]]]] = []
    for slug in sorted(topics_map):
        ids = sorted(topics_map[slug])
        for ci in range(0, len(ids), cs):
            jobs.append((f"s2:{slug}#{ci // cs + 1}", slug, [cand_by_id[i] for i in ids[ci : ci + cs]]))

    done_jobs = load_ckpt(ckpt_path)
    pending = [j for j in jobs if j[0] not in done_jobs]
    print(f"[stage2] slice_jobs={len(jobs)} pending={len(pending)}")

    lock = threading.Lock()
    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = {
                pool.submit(dedup_slice, client, model_id, jid, slug, bucket, existing_refs, cand_by_id, ledger, args.refs_cap): jid
                for jid, slug, bucket in pending
            }
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                jid = futs[fut]
                try:
                    res = fut.result()
                    done_jobs[jid] = res
                    with lock:
                        append_ckpt(ckpt_path, res)
                    print(
                        f"  [s2 {i}/{len(pending)}] {jid:<40} in={res['input_count']:<2} refs={res['refs_provided']:<2} "
                        f"kept={len(res['kept']):<2} dup={len(res['dropped_existing_overlap']):<2} "
                        f"low={len(res['dropped_low_value']):<2} recov={res['missing_recovered']}"
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"  [s2 {i}/{len(pending)}] ERR {jid}: {exc}")

    valid_slug_set = set(topics_map)
    slice_kept_by_topic: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for jid, res in done_jobs.items():
        if jid.startswith("s2:") and jid in {j for j, _, _ in jobs} and res.get("kind") == "slice":
            slice_kept_by_topic[res["topic_slug"]].extend(res["kept"])
    slice_kept_by_topic = {s: v for s, v in slice_kept_by_topic.items() if s in valid_slug_set}

    m2_jobs: list[tuple[str, str, list[dict[str, Any]]]] = []
    m2cs = max(10, args.m2_chunk_size)
    for slug in sorted(slice_kept_by_topic):
        entries = sorted(slice_kept_by_topic[slug], key=lambda x: x["merged_from"][0])
        n_slices_topic = sum(1 for jid, res in done_jobs.items() if jid.startswith(f"s2:{slug}#") and res.get("kind") == "slice")
        if n_slices_topic < 2:
            continue
        for ci in range(0, len(entries), m2cs):
            m2_jobs.append((f"m2:{slug}#{ci // m2cs + 1}", slug, entries[ci : ci + m2cs]))

    m2_done = {k: v for k, v in done_jobs.items() if k.startswith("m2:")}
    m2_pending = [j for j in m2_jobs if j[0] not in m2_done]
    print(f"[stage2 merge2] jobs={len(m2_jobs)} pending={len(m2_pending)}")

    if m2_pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = {
                pool.submit(merge2_batch, client, model_id, jid, slug, entries, ledger): jid
                for jid, slug, entries in m2_pending
            }
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                jid = futs[fut]
                try:
                    res = fut.result()
                    done_jobs[jid] = res
                    with lock:
                        append_ckpt(ckpt_path, res)
                    print(f"  [m2 {i}/{len(m2_pending)}] {jid:<40} in={res['input_count']:<2} kept={len(res['kept']):<2} recov={res['missing_recovered']}")
                except Exception as exc:  # noqa: BLE001
                    print(f"  [m2 {i}/{len(m2_pending)}] ERR {jid}: {exc}")

    valid_s2 = {jid for jid, _, _ in jobs}
    valid_m2 = {jid for jid, _, _ in m2_jobs}

    slice_kept_by_topic = collections.defaultdict(list)
    for jid, res in done_jobs.items():
        if jid in valid_s2 and res.get("kind") == "slice":
            slice_kept_by_topic[res["topic_slug"]].extend(res["kept"])

    m2_kept_by_topic: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    m2_consumed_entry_keys: dict[str, set[frozenset[str]]] = collections.defaultdict(set)
    for jid, slug, entries in m2_jobs:
        res = done_jobs.get(jid)
        if jid in valid_m2 and res and res.get("kind") == "merge2":
            m2_kept_by_topic[slug].extend(res["kept"])
            for e in entries:
                m2_consumed_entry_keys[slug].add(frozenset(e["merged_from"]))

    final_kept_by_topic: dict[str, list[dict[str, Any]]] = {}
    for slug in set(slice_kept_by_topic) | set(m2_kept_by_topic):
        merged = list(m2_kept_by_topic.get(slug, []))
        for e in slice_kept_by_topic.get(slug, []):
            if frozenset(e["merged_from"]) not in m2_consumed_entry_keys.get(slug, set()):
                merged.append(e)
        final_kept_by_topic[slug] = sorted(merged, key=lambda x: x["merged_from"][0])

    all_kept: list[dict[str, Any]] = []
    for slug in sorted(final_kept_by_topic):
        all_kept.extend(final_kept_by_topic[slug])
    all_kept.sort(key=lambda x: (x["topic_slug"], x["merged_from"][0]))

    records = [{"dedup_id": f"J{i:04d}", **item} for i, item in enumerate(all_kept, 1)]
    write_jsonl_crlf(out_jsonl, records)

    all_drop_ov = [d for jid, res in done_jobs.items() if res.get("kind") == "slice" for d in res["dropped_existing_overlap"]]
    all_drop_lv = [d for jid, res in done_jobs.items() if res.get("kind") == "slice" for d in res["dropped_low_value"]]

    _write_report(report_path, model_id, t0, ledger, candidates, topics_map, all_kept, all_drop_ov, all_drop_lv, done_jobs, jobs, m2_jobs)
    _write_stats(stats_path, ledger, t0, extra={"stage": "complete"})

    print(
        f"[DONE] kept={len(all_kept)} dup={len(all_drop_ov)} low={len(all_drop_lv)} "
        f"slice_jobs={len(jobs)} m2_jobs={len(m2_jobs)} tok={ledger.prompt_tokens + ledger.completion_tokens:,} "
        f"est_cost={ledger.est_cost:.4f} elapsed={time.monotonic() - t0:.0f}s"
    )
    print(f"[out] {out_jsonl}")
    print(f"[out] {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
