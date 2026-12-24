"""Local CPU-only ONNX Runtime offline fallback embedder (STRICTLY zero GPU / zero torch)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

from agent_memory.config import FallbackEmbedConfig
from agent_memory.embedder.base import (
    Embedder,
    OfflineEmbedderUnavailableError,
    normalize_and_truncate,
)
from agent_memory.schema import EmbedRole, EmbeddingFingerprint

_BGE_ZH_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
_QWEN3_QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)


def _find_onnx_file(model_path: Path) -> Path | None:
    candidates = [
        model_path / "model_quantized.onnx",
        model_path / "model_int8.onnx",
        model_path / "onnx" / "model_quantized.onnx",
        model_path / "onnx" / "model_q4.onnx",
        model_path / "onnx" / "model_int8.onnx",
        model_path / "model.onnx",
        model_path / "onnx" / "model.onnx",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    if model_path.is_dir():
        found = sorted(model_path.rglob("*.onnx"))
        if found:
            return found[0]
    return None


def _find_tokenizer_file(model_path: Path) -> Path | None:
    cand = model_path / "tokenizer.json"
    if cand.is_file():
        return cand
    return None


class LocalCpuOnnxEmbedder(Embedder):
    """Pure CPU ONNX Runtime embedder supporting BGE-small-zh and Qwen3-Embedding ONNX models."""

    role: EmbedRole = "offline_fallback"

    def __init__(
        self,
        cfg: FallbackEmbedConfig,
        models_root: Path,
        *,
        onnx_file: Path | None = None,
        tokenizer_file: Path | None = None,
        pooling: str | None = None,
        max_length: int = 512,
    ) -> None:
        if cfg.provider != "CPUExecutionProvider":
            raise ValueError("LocalCpuOnnxEmbedder strictly requires CPUExecutionProvider")
        self.cfg = cfg
        self.fingerprint: EmbeddingFingerprint = cfg.to_fingerprint()
        self.model_path = models_root / cfg.model_dir
        self._onnx_file = onnx_file
        self._tokenizer_file = tokenizer_file
        self._pooling = pooling
        self.max_length = max_length
        self._session: Any = None
        self._tokenizer: Any = None
        self._input_names: set[str] = set()
        self._kv_inputs: list[tuple[str, int, int, str]] = []
        self._primary_output_name: str | None = None
        self._pad_id: int = 0

    def resolved_onnx_file(self) -> Path | None:
        return self._onnx_file or _find_onnx_file(self.model_path)

    def resolved_tokenizer_file(self) -> Path | None:
        return self._tokenizer_file or _find_tokenizer_file(self.model_path)

    def is_available(self) -> bool:
        if not self.cfg.enabled:
            return False
        onnx_f = self.resolved_onnx_file()
        tok_f = self.resolved_tokenizer_file()
        return bool(onnx_f and onnx_f.is_file() and tok_f and tok_f.is_file())

    def _detect_pooling(self) -> str:
        if self._pooling:
            return self._pooling
        mid = self.cfg.model_id.lower()
        if "qwen3-embedding" in mid or "qwen" in mid:
            return "last_token"
        if "bge-" in mid:
            return "cls"
        return "mean"

    def _format_texts(self, texts: Sequence[str], *, is_query: bool) -> list[str]:
        if not is_query:
            return [str(t) for t in texts]
        mid = self.cfg.model_id.lower()
        if "bge-small-zh" in mid or "bge-base-zh" in mid or "bge-large-zh" in mid:
            return [_BGE_ZH_QUERY_PREFIX + str(t) for t in texts]
        if "qwen3-embedding" in mid:
            return [_QWEN3_QUERY_PREFIX + str(t) for t in texts]
        return [str(t) for t in texts]

    def _ensure_loaded(self) -> None:
        if self._session is not None and self._tokenizer is not None:
            return
        onnx_f = self.resolved_onnx_file()
        tok_f = self.resolved_tokenizer_file()
        if not onnx_f or not onnx_f.is_file() or not tok_f or not tok_f.is_file():
            raise OfflineEmbedderUnavailableError(
                f"Offline CPU model files not found under {self.model_path}"
            )
        try:
            import onnxruntime as ort  # type: ignore[import-untyped]
            from tokenizers import Tokenizer  # type: ignore[import-untyped]
        except ImportError as exc:
            raise OfflineEmbedderUnavailableError(
                f"onnxruntime / tokenizers not installed: {exc}"
            ) from exc

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # Hard-lock strictly to CPUExecutionProvider; never allow CUDA/DirectML/AUTO.
        self._session = ort.InferenceSession(
            str(onnx_f),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        active_providers = self._session.get_providers()
        if active_providers != ["CPUExecutionProvider"]:
            raise OfflineEmbedderUnavailableError(
                f"Refusing non-CPU ONNX providers: {active_providers}"
            )
        inputs = self._session.get_inputs()
        self._input_names = {inp.name for inp in inputs}
        self._kv_inputs = []
        for inp in inputs:
            if inp.name.startswith("past_key_values."):
                # Expected shape: [batch_size, num_kv_heads, past_seq_len, head_dim]
                n_heads = int(inp.shape[1]) if len(inp.shape) >= 4 and isinstance(inp.shape[1], int) else 8
                head_dim = int(inp.shape[3]) if len(inp.shape) >= 4 and isinstance(inp.shape[3], int) else 128
                self._kv_inputs.append((inp.name, n_heads, head_dim, str(inp.type)))
        outputs = self._session.get_outputs()
        self._primary_output_name = outputs[0].name if outputs else None

        tokenizer = Tokenizer.from_file(str(tok_f))
        compiled = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
        pad_id = compiled.token_to_id("[PAD]")
        if pad_id is None:
            pad_id = compiled.token_to_id("<|endoftext|>")
        self._pad_id = int(pad_id) if pad_id is not None else 0
        self._tokenizer = compiled

    def _run_batch(self, texts: Sequence[str]) -> list[list[float]]:
        import numpy as np

        self._ensure_loaded()
        encodings = self._tokenizer.encode_batch(list(texts))
        pooling = self._detect_pooling()
        left_pad = pooling == "last_token"

        id_seqs = [list(e.ids[: self.max_length]) for e in encodings]
        mask_seqs = [list(e.attention_mask[: self.max_length]) for e in encodings]
        type_seqs = [
            list(e.type_ids[: self.max_length]) if getattr(e, "type_ids", None) else [0] * len(ids)
            for e, ids in zip(encodings, id_seqs)
        ]
        max_len = max((len(s) for s in id_seqs), default=1)
        bsz = len(id_seqs)

        input_ids = np.full((bsz, max_len), self._pad_id, dtype=np.int64)
        attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
        token_type_ids = np.zeros((bsz, max_len), dtype=np.int64)
        for i, (ids, mask, tids) in enumerate(zip(id_seqs, mask_seqs, type_seqs)):
            n = len(ids)
            if n == 0:
                continue
            if left_pad:
                input_ids[i, max_len - n :] = ids
                attention_mask[i, max_len - n :] = mask
                token_type_ids[i, max_len - n :] = tids
            else:
                input_ids[i, :n] = ids
                attention_mask[i, :n] = mask
                token_type_ids[i, :n] = tids

        feeds: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = token_type_ids
        if "position_ids" in self._input_names:
            pos = np.cumsum(attention_mask, axis=1) - 1
            pos = np.where(attention_mask == 1, pos, 0).astype(np.int64)
            feeds["position_ids"] = pos
        for kv_name, n_heads, head_dim, kv_type in self._kv_inputs:
            np_dtype = np.float16 if "float16" in kv_type else np.float32
            feeds[kv_name] = np.zeros((bsz, n_heads, 0, head_dim), dtype=np_dtype)

        out_names = [self._primary_output_name] if self._primary_output_name else None
        outputs = self._session.run(out_names, feeds)
        hidden = np.asarray(outputs[0], dtype=np.float32)

        if hidden.ndim == 2:
            pooled = hidden
        elif hidden.ndim == 3:
            pooling = self._detect_pooling()
            if pooling == "cls":
                pooled = hidden[:, 0, :]
            elif pooling == "last_token":
                # Left-padded decoder outputs have last real token at index -1; also safe for right-padding.
                left_padded = bool(np.all(attention_mask[:, -1] == 1))
                if left_padded:
                    pooled = hidden[:, -1, :]
                else:
                    seq_lens = attention_mask.sum(axis=1) - 1
                    pooled = hidden[np.arange(hidden.shape[0]), seq_lens, :]
            else:
                mask = attention_mask[:, :, None].astype(np.float32)
                denom = np.clip(mask.sum(axis=1), 1e-9, None)
                pooled = (hidden * mask).sum(axis=1) / denom
        else:
            raise OfflineEmbedderUnavailableError(
                f"Unexpected ONNX output tensor rank: {hidden.ndim}"
            )

        return [
            normalize_and_truncate(
                row.tolist(),
                self.fingerprint.target_dim,
                supports_mrl=self.fingerprint.supports_mrl,
            )
            for row in pooled
        ]

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        formatted = self._format_texts(texts, is_query=is_query)
        bsz = max(1, self.cfg.batch_size)
        out: list[list[float]] = []
        for start in range(0, len(formatted), bsz):
            out.extend(self._run_batch(formatted[start : start + bsz]))
        return out
