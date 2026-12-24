"""Embedder abstract interface and strict MRL truncation + L2 normalization contract."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Sequence

from agent_memory.schema import EmbedRole, EmbeddingFingerprint


class EmbedderError(RuntimeError):
    """Base error for embedder operations."""


class DimensionMismatchError(ValueError):
    """Raised when vector length violates target_dim or MRL constraints."""


class OfflineEmbedderUnavailableError(EmbedderError):
    """Raised when local CPU fallback model or runtime is not ready."""


def l2_normalize(vec: Sequence[float]) -> list[float]:
    """L2-normalize a finite float vector."""
    vals = [float(x) for x in vec]
    if not vals:
        raise DimensionMismatchError("Empty embedding vector is not allowed")
    sq_sum = 0.0
    for v in vals:
        if not math.isfinite(v):
            raise ValueError("Embedding vector contains NaN or Inf")
        sq_sum += v * v
    norm = math.sqrt(sq_sum)
    if norm <= 1e-12:
        raise ValueError("Zero-norm embedding vector cannot be normalized")
    inv = 1.0 / norm
    return [v * inv for v in vals]


def normalize_and_truncate(
    vec: Sequence[float],
    target_dim: int,
    *,
    supports_mrl: bool = False,
) -> list[float]:
    """Enforce target_dim + MRL truncation rules and return an L2-normalized vector.

    - len(vec) == target_dim -> L2 normalize.
    - len(vec) > target_dim and supports_mrl -> truncate prefix to target_dim, then L2 normalize.
    - len(vec) < target_dim or (len(vec) > target_dim and not supports_mrl) -> raise DimensionMismatchError.
    """
    if target_dim <= 0:
        raise ValueError(f"target_dim must be positive, got {target_dim}")
    actual = len(vec)
    if actual < target_dim:
        raise DimensionMismatchError(
            f"Embedding dim {actual} is smaller than required target_dim {target_dim}"
        )
    if actual > target_dim:
        if not supports_mrl:
            raise DimensionMismatchError(
                f"Embedding dim {actual} != target_dim {target_dim} for non-MRL model"
            )
        vec = vec[:target_dim]
    return l2_normalize(vec)


class Embedder(ABC):
    """Abstract embedder contract; implementations must never mutate SQLite tables."""

    role: EmbedRole
    fingerprint: EmbeddingFingerprint

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if credentials / local model files are present for attempting calls."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        """Embed a batch of texts and return normalized vectors matching fingerprint.target_dim."""
