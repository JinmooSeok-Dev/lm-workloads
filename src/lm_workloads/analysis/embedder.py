"""Embedder — prompt 본문을 고정 차원 벡터로 변환 (W7+ dogfooding 트랙).

설계 원칙:
  - 기본 구현은 외부 모델 의존성 없이 동작해야 한다 (sklearn HashingVectorizer).
  - 무거운 모델(bge-m3 등)은 옵션 의존성으로 lazy 로딩.
  - 본문 텍스트는 어댑터/Embedder 메모리 안에서만 사용. 영속 산출물은 벡터뿐.

흐름:
  prompt(str) ──► Embedder.embed_one() ──► np.ndarray[dim] (float32)
  prompt list  ──► Embedder.embed()     ──► np.ndarray[N, dim]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np


class Embedder(ABC):
    """텍스트 → 고정 차원 임베딩.

    구현체는 (1) deterministic한 vector 반환, (2) `dim` 일정, (3) `model_id` 식별을 보장한다.
    """

    name: ClassVar[str]

    @property
    @abstractmethod
    def dim(self) -> int: ...

    @property
    @abstractmethod
    def model_id(self) -> str: ...

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """N개 텍스트 → (N, dim) float32."""

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class HashEmbedder(Embedder):
    """sklearn HashingVectorizer 기반 cheap embedder.

    외부 모델 의존성 없이 결정론적으로 동작. 어휘/도메인이 충분히 다양한
    트래픽이면 KMeans 정도의 거친 의미 클러스터링은 가능. bge-m3 같은
    고품질 임베딩이 필요하면 SentenceTransformerEmbedder로 swap.
    """

    name: ClassVar[str] = "hash"

    def __init__(self, *, n_features: int = 256, ngram_range: tuple[int, int] = (1, 2)) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer  # 지연 import

        self._n_features = int(n_features)
        self._ngram_range = ngram_range
        self._vec = HashingVectorizer(
            n_features=self._n_features,
            ngram_range=ngram_range,
            alternate_sign=False,
            norm="l2",
            analyzer="word",
            lowercase=True,
        )

    @property
    def dim(self) -> int:
        return self._n_features

    @property
    def model_id(self) -> str:
        lo, hi = self._ngram_range
        return f"hash:n_features={self._n_features},ngram={lo}-{hi}"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._n_features), dtype=np.float32)
        # 빈 문자열 방어 — HashingVectorizer는 빈 입력도 처리하나 결과는 0 vector
        clean = [t if isinstance(t, str) and t else " " for t in texts]
        mat = self._vec.transform(clean)  # sparse CSR
        dense = mat.toarray().astype(np.float32)
        return dense


def pack_vec(vec: np.ndarray) -> bytes:
    """float32 1D 배열 → bytes (DuckDB BLOB 컬럼용)."""
    arr = np.asarray(vec, dtype=np.float32).ravel()
    return arr.tobytes()


def unpack_vec(blob: bytes, dim: int) -> np.ndarray:
    """bytes → (dim,) float32 ndarray."""
    arr = np.frombuffer(blob, dtype=np.float32)
    if arr.shape[0] != dim:
        raise ValueError(f"dim mismatch: blob has {arr.shape[0]}, expected {dim}")
    return arr.copy()  # frombuffer는 read-only buffer view를 반환
