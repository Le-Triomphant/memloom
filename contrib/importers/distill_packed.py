"""Cost-optimized clustered-batch distiller for extracted session transcripts.

Packs similar sessions together (local TF-IDF + greedy bin-packing) so each API call
simultaneously distills AND deduplicates multiple related sessions in one shot.

Strictly read-only w.r.t. vault/ and source session stores.
Redaction is applied before outbound LLM calls and before writing outputs to disk.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import threading
import time
import tomllib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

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

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,}|[\u4e00-\u9fff]{2,}")
_DEFAULT_STOP_DIRS: set[str] = {""}
_STOP_TOKS = {
    "user", "assistant", "the", "and", "for", "with", "that", "this", "from", "are", "you",
    "your", "not", "can", "will", "have", "has", "was", "were", "but", "into", "json", "file",
    "code", "path", "true", "false", "null", "none", "https", "http", "com", "org", "xyz",
    "一个", "可以", "需要", "已经", "没有", "现在", "如果", "这个", "那个", "然后", "或者", "因为",
    "所以", "进行", "使用", "问题", "查看", "检查", "一下", "我们", "你们", "他们", "什么", "怎么",
    "是否", "直接", "完成", "开始", "当前", "文件", "目录", "内容", "执行", "运行", "输出", "修改",
}

PACKED_SYSTEM_PROMPT = """\
You are a concise distiller for a local cross-agent shared memory vault.
You will receive 1 or more session transcripts grouped by topic similarity
(each prefixed with === SESSION [S#] ... ===).

Rules:
1. Extract only durable, reusable atomic facts: cross-project preferences, verified gotchas (symptom + root cause + workaround), architectural decisions, and stable path/port/config conventions.
2. Deduplicate across sessions in the same batch and list every contributing short ref in `refs` (e.g. `["S1","S3"]`).
3. Output at most 8 memories per multi-session batch (at most 4 for a single-session batch). Keep each `claim` concise (<= 100 chars / words) while retaining key paths, numbers, and error codes.
4. If the batch has no durable value, return `{"memories": []}`.
5. Never include credentials, API keys, tokens, cookies, or passwords.
6. Output valid JSON only:
{"memories":[{"topic_slug":"kebab-case","title":"short title","claim":"self-contained fact","confidence":0.85,"refs":["S1"],"tags":["tag"]}]}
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


def validate_api_config(api_base: str, api_key: str) -> tuple[bool, str]:
    base = (api_base or "").strip()
    key = (api_key or "").strip()
    if not key:
        return False, "API key is empty (set MEMORY_CONSOLIDATE_API_KEY)"
    ok_url, url_err = validate_api_base_url(base)
    if not ok_url:
        return False, url_err
    return True, ""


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
    timeout_s = 120.0
    cfg_path = root_dir / "config.toml"
    if cfg_path.exists():
        with cfg_path.open("rb") as f:
            cons = tomllib.load(f).get("consolidator", {})
        api_base = api_base or str(cons.get("api_base", DEFAULT_API_BASE)).strip()
        model_id = model_id or str(cons.get("model_id", DEFAULT_MODEL)).strip()
        timeout_s = max(120.0, float(cons.get("timeout_s", 60.0)))
    return api_base or DEFAULT_API_BASE, api_key, model_id or DEFAULT_MODEL, timeout_s


def trim_session(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.45)
    tail = max_chars - head
    return text[:head] + "\n...[middle truncated]...\n" + text[-tail:]


def tokenize(text: str) -> Counter[str]:
    c: Counter[str] = Counter()
    for m in _TOKEN_RE.findall(text.lower()):
        if m in _STOP_TOKS or m.isdigit():
            continue
        if "\u4e00" <= m[0] <= "\u9fff":
            if len(m) == 2:
                c[m] += 1
            else:
                for i in range(len(m) - 1):
                    bg = m[i : i + 2]
                    if bg not in _STOP_TOKS:
                        c[bg] += 1
        elif len(m) >= 3:
            c[m] += 1
    return c


def load_remaining_sessions(
    in_dir: Path,
    sources: list[str],
    max_session_chars: int,
    *,
    stop_dirs: set[str] | None = None,
) -> list[dict[str, Any]]:
    norm_stops = _DEFAULT_STOP_DIRS | {
        d.strip().lower().rstrip("\\/") for d in (stop_dirs or set()) if d.strip()
    }
    done_ids: set[str] = set()
    for src in sources:
        dist_p = in_dir / src / "distilled.jsonl"
        if dist_p.exists():
            for ln in dist_p.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    o = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if o.get("status") == "ok" and o.get("session_id"):
                    done_ids.add(str(o["session_id"]))

    items: list[dict[str, Any]] = []
    for src in sources:
        ext_p = in_dir / src / "extracted.jsonl"
        if not ext_p.exists():
            continue
        for ln in ext_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
            except json.JSONDecodeError:
                continue
            meta = o["meta"]
            sid = meta["session_id"]
            if sid in done_ids:
                continue
            txt = trim_session(o["text"], max_session_chars)
            title = meta.get("title", "")
            d = (meta.get("directory") or "").strip().lower().rstrip("\\/")
            tf = tokenize(title + " " + title + " " + txt[:2200])
            if d and d not in norm_stops:
                tf[f"dir:{d}"] = 4
            items.append(
                {
                    "source": src,
                    "session_id": sid,
                    "title": title,
                    "directory": meta.get("directory", ""),
                    "time_range": [meta.get("first_timestamp", ""), meta.get("last_timestamp", "")],
                    "chars": len(txt),
                    "tf": tf,
                    "text": txt,
                }
            )
    return items


def build_tfidf(items: list[dict[str, Any]]) -> None:
    df: Counter[str] = Counter()
    for it in items:
        for k in it["tf"]:
            df[k] += 1
    n = len(items)
    for it in items:
        vec: dict[str, float] = {}
        norm_sq = 0.0
        for k, cnt in it["tf"].items():
            if df[k] <= 1 or df[k] > n * 0.65:
                continue
            w = (1.0 + math.log(cnt)) * math.log((n + 1) / (df[k] + 1))
            vec[k] = w
            norm_sq += w * w
        norm = math.sqrt(norm_sq) or 1.0
        top = sorted(vec.items(), key=lambda x: -x[1])[:40]
        it["vec"] = {k: v / norm for k, v in top}


def cos_sim(v1: dict[str, float], v2: dict[str, float]) -> float:
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    return sum(w * v2.get(k, 0.0) for k, w in v1.items())


def cluster_and_pack(
    items: list[dict[str, Any]],
    max_batch_chars: int = 22000,
    max_per_batch: int = 8,
) -> list[list[dict[str, Any]]]:
    """Greedy similarity-ordered bin packing: always prefers most similar open batch."""
    if not items:
        return []
    build_tfidf(items)
    ordered = sorted(items, key=lambda x: -x["chars"])
    batches: list[dict[str, Any]] = []
    for it in ordered:
        best_i = -1
        best_sim = -1.0
        for bi, b in enumerate(batches):
            if len(b["items"]) >= max_per_batch:
                continue
            if b["chars"] + it["chars"] > max_batch_chars:
                continue
            s = cos_sim(it["vec"], b["centroid"])
            if s > best_sim:
                best_sim = s
                best_i = bi
        if best_i >= 0:
            b = batches[best_i]
            b["items"].append(it)
            b["chars"] += it["chars"]
            for k, w in it["vec"].items():
                b["centroid"][k] = b["centroid"].get(k, 0.0) + w
            norm = math.sqrt(sum(v * v for v in b["centroid"].values())) or 1.0
            for k in list(b["centroid"]):
                b["centroid"][k] /= norm
        else:
            batches.append({"items": [it], "chars": it["chars"], "centroid": dict(it["vec"])})
    return [b["items"] for b in batches]


def parse_llm_json(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    m = _JSON_FENCE_RE.search(raw)
    if m:
        return json.loads(m.group(1))
    s = raw.find("{")
    e = raw.rfind("}")
    if s != -1 and e != -1 and e > s:
        return json.loads(raw[s : e + 1])
    raise ValueError("No valid JSON found")


def distill_batch(
    client: OpenAI,
    model_id: str,
    batch_id: str,
    batch: list[dict[str, Any]],
    max_retries: int = 2,
) -> dict[str, Any]:
    ref_map: dict[str, dict[str, Any]] = {}
    parts: list[str] = []
    for i, it in enumerate(batch, 1):
        tag = f"S{i}"
        ref_map[tag] = {
            "source": it["source"],
            "session_id": it["session_id"],
            "directory": it["directory"],
            "time_range": it["time_range"],
        }
        safe_title = scan_and_guard(str(it.get("title") or "")[:50], mode="redact").sanitized_text
        # Omit raw session_id and local directory from outbound LLM prompts; map back via ref_map locally.
        parts.append(
            f"=== SESSION [{tag}] src={it['source']} title={safe_title or '(untitled)'} ===\n"
            f"{it['text']}"
        )
    max_items = 4 if len(batch) == 1 else 8
    raw_user_content = f"(Batch of {len(batch)} sessions; output at most {max_items} items)\n\n" + "\n\n".join(parts)
    # Redact outbound payload before sending to external LLM API.
    outbound_content = scan_and_guard(raw_user_content, mode="redact").sanitized_text

    last_err = ""
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model_id,
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": PACKED_SYSTEM_PROMPT},
                    {"role": "user", "content": outbound_content},
                ],
            )
            content = (resp.choices[0].message.content or "").strip()
            parsed = parse_llm_json(content)
            # Redact LLM response before parsing/persisting results.
            safe_str = scan_and_guard(json.dumps(parsed, ensure_ascii=False), mode="redact").sanitized_text
            parsed = json.loads(safe_str)
            mems = parsed.get("memories") or []
            resolved_mems: list[dict[str, Any]] = []
            for m in mems:
                if not isinstance(m, dict):
                    continue
                refs = [r for r in (m.get("refs") or []) if r in ref_map]
                if not refs:
                    refs = list(ref_map.keys())
                resolved_mems.append(
                    {
                        "topic_slug": str(m.get("topic_slug") or "misc-tools-env").strip(),
                        "title": str(m.get("title") or "").strip(),
                        "claim": str(m.get("claim") or "").strip(),
                        "confidence": float(m.get("confidence") or 0.85),
                        "tags": list(m.get("tags") or []),
                        "sources": sorted({ref_map[r]["source"] for r in refs}),
                        "source_session_ids": sorted({ref_map[r]["session_id"] for r in refs}),
                    }
                )
            u = resp.usage
            return {
                "batch_id": batch_id,
                "status": "ok",
                "processed_at": utc_now_iso(),
                "model": model_id,
                "session_count": len(batch),
                "session_ids": [it["session_id"] for it in batch],
                "usage": {
                    "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(u, "completion_tokens", 0) or 0),
                    "total_tokens": int(getattr(u, "total_tokens", 0) or 0),
                },
                "memories": resolved_mems,
            }
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(1.5 * (2**attempt))

    return {
        "batch_id": batch_id,
        "status": "error",
        "processed_at": utc_now_iso(),
        "model": model_id,
        "session_count": len(batch),
        "session_ids": [it["session_id"] for it in batch],
        "error": scan_and_guard(last_err, mode="redact").sanitized_text,
        "memories": [],
    }


def write_report(out_path: Path, report_path: Path) -> dict[str, int]:
    latest: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if rec.get("batch_id"):
                latest[rec["batch_id"]] = rec
    ok = [r for r in latest.values() if r.get("status") == "ok"]
    err = [r for r in latest.values() if r.get("status") != "ok"]
    pt = sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in ok)
    ct = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in ok)
    tt = sum((r.get("usage") or {}).get("total_tokens", 0) for r in ok)
    all_mems = [m for r in ok for m in (r.get("memories") or [])]

    by_topic: dict[str, list[dict[str, Any]]] = {}
    for m in all_mems:
        by_topic.setdefault(m.get("topic_slug", "misc-tools-env"), []).append(m)

    lines = [
        "# Clustered-Batch Session Distillation Summary",
        "",
        f"- Generated at: {utc_now_iso()}",
        f"- Batches: {len(latest)} (ok={len(ok)}, err={len(err)})",
        f"- Extracted atomic memories: **{len(all_mems)}** ({len(by_topic)} topics)",
        f"- Total tokens: `{tt:,}` (prompt `{pt:,}` + completion `{ct:,}`)",
        "",
    ]
    for slug in sorted(by_topic):
        lines.append(f"## `{slug}` ({len(by_topic[slug])})")
        for m in sorted(by_topic[slug], key=lambda x: -float(x.get("confidence", 0))):
            srcs = ",".join(m.get("sources") or [])
            lines.append(f"- **{m.get('title', '')}** (`{srcs}`, conf={m.get('confidence')}): {m.get('claim', '')}")
        lines.append("")
    safe_report = scan_and_guard("\n".join(lines), mode="redact").sanitized_text
    report_path.write_text(safe_report, encoding="utf-8")
    return {"batches": len(latest), "ok": len(ok), "err": len(err), "mems": len(all_mems), "pt": pt, "ct": ct, "tt": tt}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clustered-batch concise distiller for extracted sessions.")
    parser.add_argument("--root", type=Path, default=None, help="Project/home root for .env and config.toml")
    parser.add_argument("--in-dir", type=Path, default=None, help="Input root containing {source}/extracted.jsonl")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <in-dir>/packed)")
    parser.add_argument("--sources", default="sqlite,jsonl,zstd", help="Comma-separated source folder names")
    parser.add_argument("--api-base", default=None, help="OpenAI-compatible API base URL")
    parser.add_argument("--model", default=None, help="Model ID override")
    parser.add_argument(
        "--stop-dir",
        action="append",
        default=[],
        help="Generic workspace directory to ignore as a clustering affinity feature (repeatable)",
    )
    parser.add_argument("--max-session-chars", type=int, default=8000)
    parser.add_argument("--max-batch-chars", type=int, default=22000)
    parser.add_argument("--max-per-batch", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    root_dir = args.root.resolve() if args.root else resolve_default_root()
    in_dir = args.in_dir.resolve() if args.in_dir else (root_dir / "cache" / "importers")
    out_dir = args.out_dir.resolve() if args.out_dir else (in_dir / "packed")

    api_base, api_key, model_id, timeout_s = load_llm_settings(
        root_dir,
        api_base_override=args.api_base,
        model_override=args.model,
    )
    sources = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
    items = load_remaining_sessions(
        in_dir,
        sources,
        max_session_chars=args.max_session_chars,
        stop_dirs=set(args.stop_dir),
    )
    batches = cluster_and_pack(items, max_batch_chars=args.max_batch_chars, max_per_batch=args.max_per_batch)
    total_chars = sum(it["chars"] for it in items)
    sizes = Counter(len(b) for b in batches)
    est_in = int(total_chars * 0.72) + len(batches) * 320
    est_out = len(batches) * 420

    print(
        f"[pack] sessions={len(items)} batches={len(batches)} chars={total_chars:,} "
        f"sizes={dict(sorted(sizes.items()))}"
    )
    ok_url, url_err = validate_api_base_url(api_base)
    print(
        f"[est]  in~{est_in:,} out~{est_out:,} total~{est_in + est_out:,} "
        f"| model={model_id} api_base={sanitize_url_for_log(api_base)}"
    )
    if not ok_url:
        print(f"[error] {url_err}", file=sys.stderr)
        return 2
    if args.dry_run:
        return 0

    ok_cfg, err_msg = validate_api_config(api_base, api_key)
    if not ok_cfg:
        print(f"[error] {err_msg}", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "pack_plan.json"
    out_path = out_dir / "packed_distilled.jsonl"
    report_path = out_dir / "packed_summary.md"

    plan_records = [
        {
            "batch_id": f"B{i:03d}",
            "chars": sum(x["chars"] for x in b),
            "sessions": [{"source": x["source"], "session_id": x["session_id"], "title": x["title"][:40]} for x in b],
        }
        for i, b in enumerate(batches, 1)
    ]
    plan_path.write_text(
        scan_and_guard(json.dumps(plan_records, ensure_ascii=False, indent=2), mode="redact").sanitized_text,
        encoding="utf-8",
    )

    done_ids: set[str] = set()
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "ok" and r.get("batch_id"):
                done_ids.add(r["batch_id"])

    indexed = [(f"B{i:03d}", b) for i, b in enumerate(batches, 1) if f"B{i:03d}" not in done_ids]
    if args.limit > 0:
        indexed = indexed[: args.limit]
    print(f"[run] pending_batches={len(indexed)} already_done={len(done_ids)} concurrency={args.concurrency}")
    if not indexed:
        st = write_report(out_path, report_path)
        print(f"[done] nothing pending; stats={st}")
        return 0

    client = OpenAI(api_key=api_key, base_url=api_base, timeout=timeout_s)
    lock = threading.Lock()
    t0 = time.monotonic()
    ok_n = err_n = mem_n = tok_n = 0
    with out_path.open("a", encoding="utf-8") as f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = [pool.submit(distill_batch, client, model_id, bid, b) for bid, b in indexed]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                rec = fut.result()
                with lock:
                    safe_line = scan_and_guard(json.dumps(rec, ensure_ascii=False), mode="redact").sanitized_text
                    f.write(safe_line + "\n")
                    f.flush()
                if rec["status"] == "ok":
                    ok_n += 1
                    mn = len(rec.get("memories") or [])
                    u = rec.get("usage") or {}
                    tn = u.get("total_tokens", 0)
                    mem_n += mn
                    tok_n += tn
                    print(
                        f"  [{i}/{len(indexed)}] OK  {rec['batch_id']} n={rec['session_count']} "
                        f"mem={mn} in={u.get('prompt_tokens', 0)} out={u.get('completion_tokens', 0)}"
                    )
                else:
                    err_n += 1
                    print(f"  [{i}/{len(indexed)}] ERR {rec['batch_id']} {rec.get('error', '')[:100]}")

    st = write_report(out_path, report_path)
    print(f"[DONE] elapsed={time.monotonic() - t0:.1f}s ok={ok_n} err={err_n} new_mem={mem_n} new_tok={tok_n:,} cumulative={st}")
    return 0 if err_n == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
