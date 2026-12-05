"""Dense embedders.

`LMStudioEmbedder` calls the OpenAI-compatible /v1/embeddings endpoint of
LM Studio. `FakeEmbedder` is a deterministic offline stand-in for tests:
it hashes stemmed terms into buckets, so texts that share words get
similar vectors.

All vectors are L2-normalized here, whatever the server returns.
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol, Sequence

from src.rag.config import Settings
from src.rag.sparse import analyze

# Instruction used by instruction-tuned embedders (query side only).
RETRIEVAL_TASK = (
    "Given a request for Romanian song lyrics, retrieve Romanian poem "
    "stanzas with a similar theme, imagery and mood"
)


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def l2_normalize(vec: Sequence[float]) -> list[float]:
    values = [float(x) for x in vec]
    if not all(math.isfinite(x) for x in values):
        raise EmbeddingError("embedding contains NaN or infinity")
    norm = math.sqrt(sum(x * x for x in values))
    if norm == 0:
        raise EmbeddingError("embedding has zero length")
    return [x / norm for x in values]


def average(vectors: Sequence[Sequence[float]]) -> list[float]:
    """Mean of normalized vectors, renormalized (used by HyDE)."""
    if not vectors:
        raise ValueError("no vectors to average")
    dim = len(vectors[0])
    total = [0.0] * dim
    for vec in vectors:
        for i, x in enumerate(vec):
            total[i] += x
    return l2_normalize(total)


def query_text(text: str, kind: str) -> str:
    """Apply the query prefix the embedding model was trained with."""
    if kind in ("qwen3", "e5-instruct"):
        return f"Instruct: {RETRIEVAL_TASK}\nQuery: {text}"
    return text  # bge-m3 uses no prefix


class LMStudioEmbedder:
    def __init__(self, settings: Settings, batch_size: int = 32, client=None):
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                timeout=settings.http_timeout,
            )
        self._client = client
        self.model = settings.embed_model
        self.kind = settings.embed_kind
        self.dim = settings.embed_dim
        self.batch_size = batch_size

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            try:
                resp = self._client.embeddings.create(model=self.model, input=batch)
            except Exception as exc:  # network, model not loaded, ...
                raise EmbeddingError(f"embedding request failed: {exc}") from exc
            rows = sorted(resp.data, key=lambda d: d.index)
            for row in rows:
                if len(row.embedding) != self.dim:
                    raise EmbeddingError(
                        f"model returned {len(row.embedding)} dims, "
                        f"LMUSIC_EMBED_DIM is {self.dim}"
                    )
                out.append(l2_normalize(row.embedding))
        return out

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([query_text(text, self.kind)])[0]


class FakeEmbedder:
    """Offline, deterministic embedder for tests."""

    def __init__(self, dim: int = 64):
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for term in analyze(text) or ["<empty>"]:
            digest = hashlib.sha256(term.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            vec[bucket] += 1.0 if digest[4] % 2 else -1.0
        if not any(vec):
            vec[0] = 1.0
        return l2_normalize(vec)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
