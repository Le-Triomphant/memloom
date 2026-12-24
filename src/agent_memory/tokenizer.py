"""Chinese + English + code/path hybrid tokenizer, FTS5 query builder, and text chunker."""

from __future__ import annotations

import math
import re
import unicodedata
import warnings
from dataclasses import dataclass

TOKENIZER_VER = "jieba_hybrid_v1"

_JIEBA_LOADED = False
_JIEBA_MOD = None

_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_TECH_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:\\\-+@#]*[A-Za-z0-9]|[A-Za-z0-9]")
_PATH_SPLIT_RE = re.compile(r"[/\\:._\-+@#]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?;\n])")
_STOP_WORDS = frozenset(
    {
        "的",
        "了",
        "在",
        "是",
        "我",
        "有",
        "和",
        "就",
        "不",
        "人",
        "都",
        "一",
        "一个",
        "上",
        "也",
        "很",
        "到",
        "说",
        "要",
        "去",
        "你",
        "会",
        "着",
        "没有",
        "看",
        "好",
        "自己",
        "这",
        "the",
        "a",
        "an",
        "is",
        "are",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "and",
        "or",
    }
)


def _get_jieba():
    global _JIEBA_LOADED, _JIEBA_MOD
    if not _JIEBA_LOADED:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SyntaxWarning)
            import jieba  # type: ignore[import-untyped]

            jieba.setLogLevel(60)  # Silence stdout/stderr dictionary loading logs (critical for stdio MCP)
            _JIEBA_MOD = jieba
            _JIEBA_LOADED = True
    return _JIEBA_MOD


def _normalize_for_tokens(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")


def extract_tokens(text: str, *, for_query: bool = False) -> list[str]:
    """Extract normalized search tokens preserving Chinese words, ASCII identifiers, error codes, and path segments."""
    norm = _normalize_for_tokens(text)
    if not norm.strip():
        return []

    jieba = _get_jieba()
    tokens: list[str] = []

    # 1. CJK runs segmented with jieba search mode (adds sub-words for better recall).
    for match in _CJK_RUN_RE.finditer(norm):
        run = match.group(0)
        seg_iter = jieba.cut(run, cut_all=False) if for_query else jieba.cut_for_search(run)
        for tok in seg_iter:
            t = tok.strip()
            if not t:
                continue
            if for_query and t in _STOP_WORDS and len(run) > 2:
                continue
            tokens.append(t)
        # For very short 2-char CJK query/runs, also keep whole run so exact 2-char lookups always match.
        if len(run) == 2 and run not in tokens:
            tokens.append(run)

    # 2. ASCII / alphanumeric technical tokens (error codes like WinError 32, HTTP 406, paths, flags).
    for match in _TECH_TOKEN_RE.finditer(norm):
        raw_tok = match.group(0).lower()
        if not raw_tok:
            continue
        if for_query and raw_tok in _STOP_WORDS:
            continue
        # Keep full token (normalized punctuation -> underscore-safe) and sub-parts of paths/identifiers.
        parts = [p for p in _PATH_SPLIT_RE.split(raw_tok) if p]
        if len(parts) > 1:
            joined = "_".join(parts)
            tokens.append(joined)
            for p in parts:
                if not (for_query and p in _STOP_WORDS):
                    tokens.append(p)
        else:
            tokens.append(raw_tok)

    # Deduplicate consecutive duplicates while preserving order (for queries, deduplicate globally).
    out: list[str] = []
    if for_query:
        seen: set[str] = set()
        for t in tokens:
            if t not in seen:
                seen.add(t)
                out.append(t)
    else:
        prev = None
        for t in tokens:
            if t != prev:
                out.append(t)
                prev = t
    return out


def segment_for_fts(text: str) -> str:
    """Produce space-separated token stream stored in chunks.segmented_text for FTS5 unicode61."""
    return " ".join(extract_tokens(text, for_query=False))


def _fts_quote(term: str) -> str:
    escaped = term.replace('"', '""')
    return f'"{escaped}"'


@dataclass(frozen=True)
class FtsQueryPlan:
    strict_lexical_expr: str | None
    broad_lexical_expr: str | None
    trigram_expr: str | None
    tokens: list[str]


def build_fts_query(query: str) -> FtsQueryPlan:
    """Build safe, injection-proof FTS5 match expressions for both lexical and trigram tables."""
    norm = _normalize_for_tokens(query).strip()
    if not norm:
        return FtsQueryPlan(None, None, None, [])

    tokens = extract_tokens(norm, for_query=True)
    if not tokens:
        # Fallback to raw stripped characters if everything was filtered as stop-words.
        tokens = [t for t in re.split(r"\s+", norm.lower()) if t]

    quoted = [_fts_quote(t) for t in tokens[:24]]
    strict_expr = " AND ".join(quoted) if quoted else None
    broad_expr = " OR ".join(quoted) if quoted else None

    # Trigram FTS5 requires >= 3 characters per literal clause.
    trigram_clauses: list[str] = []
    # Extract contiguous non-whitespace spans >= 3 chars (great for paths, error codes, exact CJK phrases).
    for span in re.split(r"\s+", norm):
        cleaned = span.strip("`'\"()[]{}<>,;，。；：！？")
        if len(cleaned) >= 3:
            trigram_clauses.append(_fts_quote(cleaned))
    trigram_expr = " OR ".join(trigram_clauses[:8]) if trigram_clauses else None

    return FtsQueryPlan(
        strict_lexical_expr=strict_expr,
        broad_lexical_expr=broad_expr,
        trigram_expr=trigram_expr,
        tokens=tokens,
    )


def estimate_tokens(text: str) -> int:
    """Estimate token count for CJK + ASCII mixed text (conservative, always >= 1)."""
    if not text:
        return 1
    cjk_count = sum(len(m.group(0)) for m in _CJK_RUN_RE.finditer(text))
    other_count = max(0, len(text) - cjk_count)
    est = math.ceil(cjk_count / 1.4 + other_count / 3.8)
    return max(1, est)


def chunk_text(text: str, *, max_chars: int = 800, overlap_chars: int = 120) -> list[str]:
    """Split text into deterministic overlapping chunks preserving paragraph/sentence boundaries."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    overlap = min(max(0, overlap_chars), max_chars // 2)
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            units.append(para)
        else:
            sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for sent in sents:
                if len(sent) <= max_chars:
                    units.append(sent)
                else:
                    # Hard window split for giant uninterrupted lines (e.g., long stack traces/paths).
                    step = max(1, max_chars - overlap)
                    for start in range(0, len(sent), step):
                        part = sent[start : start + max_chars].strip()
                        if part:
                            units.append(part)
                        if start + max_chars >= len(sent):
                            break

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
            continue
        candidate = f"{current}\n{unit}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 else ""
            if tail and len(tail) + 1 + len(unit) <= max_chars:
                current = f"{tail}\n{unit}"
            else:
                current = unit
    if current:
        chunks.append(current)
    return chunks
