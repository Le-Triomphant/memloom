"""OpenAI-compatible cloud embedding client (with optional DashScope batch clamping)."""

from __future__ import annotations

import time
from typing import Sequence

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from agent_memory.config import PrimaryEmbedConfig
from agent_memory.embedder.base import Embedder, EmbedderError, normalize_and_truncate
from agent_memory.schema import EmbedRole, EmbeddingFingerprint


class CloudOpenAIEmbedder(Embedder):
    """Cloud /v1/embeddings client with retries, optional provider batch clamping, and strict dim validation."""

    role: EmbedRole = "primary"

    def __init__(self, cfg: PrimaryEmbedConfig, *, client: OpenAI | None = None) -> None:
        self.cfg = cfg
        self.fingerprint: EmbeddingFingerprint = cfg.to_fingerprint()
        self._client = client

    def is_available(self) -> bool:
        if self._client is not None:
            return True
        return bool(self.cfg.get_api_key()) and bool(self.cfg.api_base)

    def _get_client(self) -> OpenAI:
        if self._client is None:
            api_key = self.cfg.get_api_key()
            if not api_key:
                raise EmbedderError(
                    f"Missing cloud embedding API key in env var '{self.cfg.api_key_env}'"
                )
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.cfg.api_base,
                timeout=self.cfg.timeout_s,
                max_retries=0,
            )
        return self._client

    def _effective_batch_size(self) -> int:
        # DashScope OpenAI-compatible embedding endpoint caps batch input at 10 strings per request.
        if self.cfg.provider.lower() in {"dashscope", "bailian", "aliyun"}:
            return max(1, min(self.cfg.batch_size, 10))
        return max(1, self.cfg.batch_size)

    def _call_batch(self, batch: Sequence[str]) -> list[list[float]]:
        client = self._get_client()
        kwargs: dict[str, object] = {
            "model": self.cfg.model_id,
            "input": list(batch),
            "encoding_format": "float",
        }
        if self.fingerprint.supports_mrl:
            kwargs["dimensions"] = self.fingerprint.target_dim

        last_exc: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = client.embeddings.create(**kwargs)  # type: ignore[arg-type]
                items = sorted(resp.data, key=lambda d: d.index)
                if len(items) != len(batch):
                    raise EmbedderError(
                        f"Cloud embedder returned {len(items)} vectors for {len(batch)} inputs"
                    )
                return [
                    normalize_and_truncate(
                        item.embedding,
                        self.fingerprint.target_dim,
                        supports_mrl=self.fingerprint.supports_mrl,
                    )
                    for item in items
                ]
            except (APIConnectionError, APITimeoutError) as exc:
                last_exc = exc
            except APIStatusError as exc:
                if exc.status_code in {408, 409, 429, 500, 502, 503, 504}:
                    last_exc = exc
                else:
                    raise EmbedderError(
                        f"Cloud embedding HTTP {exc.status_code}: {exc.message}"
                    ) from exc
            if attempt < self.cfg.max_retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))

        raise EmbedderError(f"Cloud embedding failed after retries: {last_exc}") from last_exc

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        batch_size = self._effective_batch_size()
        out: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            out.extend(self._call_batch(chunk))
        return out
