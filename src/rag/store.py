"""Qdrant collection of stanzas: indexing and hybrid search.

One collection with two named vectors per point:
    "dense"  cosine, size = embedding dim
    "bm25"   sparse, Qdrant applies IDF (Modifier.IDF)

Search runs both as prefetches (each with the same payload filter) and
fuses them with reciprocal rank fusion (RRF) or DBSF.

Local mode (`QdrantClient(path=...)`) locks the folder: only one process
may open it. The MCP server owns the index at run time; the indexer runs
only while the server is stopped.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Sequence

from qdrant_client import QdrantClient, models

from src.rag.schema import Hit, Stanza
from src.rag.sparse import SparseVec

DENSE = "dense"
SPARSE = "bm25"


class StoreError(RuntimeError):
    pass


def open_local(path: Path, wait_s: float = 0.0) -> QdrantClient:
    """Open the on-disk index, with a clear message if it is locked.

    Qdrant local mode lets one process open a folder at a time. With
    `wait_s` > 0 a locked folder is retried until that many seconds pass
    (useful when another process opens and closes it per request).
    """
    path.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", message="Local mode is not recommended")
    deadline = time.monotonic() + wait_s
    while True:
        try:
            return QdrantClient(path=str(path))
        except RuntimeError as exc:
            if "already accessed" not in str(exc):
                raise
            if time.monotonic() >= deadline:
                raise StoreError(
                    f"{path} is open in another process (MCP server, indexer or "
                    "a retriever). Stop it, or run both with "
                    "LMUSIC_QDRANT_HOLD=0 so each opens the index only per request."
                ) from exc
            time.sleep(0.25)


def form_filter(
    n_lines: int | None = None,
    rhyme_scheme: str | None = None,
    syllables: int | None = None,
    syllable_tolerance: float = 1.0,
) -> models.Filter | None:
    must: list[models.Condition] = []
    if n_lines is not None:
        must.append(
            models.FieldCondition(key="n_lines", match=models.MatchValue(value=n_lines))
        )
    if rhyme_scheme:
        must.append(
            models.FieldCondition(
                key="rhyme_scheme",
                match=models.MatchValue(value=rhyme_scheme.upper()),
            )
        )
    if syllables is not None:
        must.append(
            models.FieldCondition(
                key="syll_mean",
                range=models.Range(
                    gte=syllables - syllable_tolerance,
                    lte=syllables + syllable_tolerance,
                ),
            )
        )
    return models.Filter(must=must) if must else None


def relaxation_ladder(
    n_lines: int | None, rhyme_scheme: str | None, syllables: int | None
) -> list[tuple[str, dict]]:
    """Filter levels from strict to none, without duplicate levels.

    Each level is named after the constraints it really applies, e.g.
    "lines+rhyme+syllables", "lines" or "none".
    """
    levels = [
        dict(n_lines=n_lines, rhyme_scheme=rhyme_scheme, syllables=syllables),
        dict(n_lines=n_lines, rhyme_scheme=rhyme_scheme),
        dict(rhyme_scheme=rhyme_scheme),
        {},
    ]
    names = {"n_lines": "lines", "rhyme_scheme": "rhyme", "syllables": "syllables"}
    out: list[tuple[str, dict]] = []
    seen: set[tuple] = set()
    for kwargs in levels:
        active = {k: v for k, v in kwargs.items() if v is not None}
        key = tuple(sorted(active.items()))
        if key not in seen:
            seen.add(key)
            name = "+".join(names[k] for k in names if k in active) or "none"
            out.append((name, active))
    return out


def one_per_poem(hits: Sequence[Hit]) -> list[Hit]:
    seen: set[str] = set()
    out: list[Hit] = []
    for hit in hits:
        if hit.stanza.poem_id not in seen:
            seen.add(hit.stanza.poem_id)
            out.append(hit)
    return out


class StanzaStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self.client = client
        self.collection = collection
        self.dim = dim

    # ---------- indexing ----------

    def create(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and not recreate:
            return
        if exists:
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                DENSE: models.VectorParams(
                    size=self.dim, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

    def upsert(
        self,
        stanzas: Sequence[Stanza],
        dense: Sequence[Sequence[float]],
        sparse: Sequence[SparseVec],
        batch_size: int = 128,
    ) -> int:
        if not (len(stanzas) == len(dense) == len(sparse)):
            raise ValueError("stanzas, dense and sparse must have the same length")
        points = []
        for stanza, dvec, svec in zip(stanzas, dense, sparse):
            if len(dvec) != self.dim:
                raise ValueError(
                    f"dense vector has {len(dvec)} dims, expected {self.dim}"
                )
            vector: dict = {DENSE: list(dvec)}
            if not svec.is_empty():
                vector[SPARSE] = models.SparseVector(
                    indices=svec.indices, values=svec.values
                )
            points.append(
                models.PointStruct(
                    id=stanza.id, vector=vector, payload=stanza.to_payload()
                )
            )
        for start in range(0, len(points), batch_size):
            self.client.upsert(self.collection, points[start : start + batch_size])
        return len(points)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    # ---------- search ----------

    def search(
        self,
        dense: Sequence[float] | None,
        sparse: SparseVec | None,
        query_filter: models.Filter | None = None,
        limit: int = 10,
        fusion: str = "rrf",
        prefetch_limit: int = 50,
    ) -> list[Hit]:
        prefetch = []
        if dense is not None:
            prefetch.append(
                models.Prefetch(
                    query=list(dense),
                    using=DENSE,
                    filter=query_filter,
                    limit=prefetch_limit,
                )
            )
        if sparse is not None and not sparse.is_empty():
            prefetch.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse.indices, values=sparse.values
                    ),
                    using=SPARSE,
                    filter=query_filter,
                    limit=prefetch_limit,
                )
            )
        if not prefetch:
            raise ValueError("need a dense or a sparse query")
        method = {"rrf": models.Fusion.RRF, "dbsf": models.Fusion.DBSF}[fusion]
        response = self.client.query_points(
            collection_name=self.collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=method),
            limit=limit,
            with_payload=True,
        )
        return [
            Hit(stanza=Stanza.from_payload(p.payload or {}), score=p.score)
            for p in response.points
        ]

    def search_relaxed(
        self,
        dense: Sequence[float] | None,
        sparse: SparseVec | None,
        n_lines: int | None = None,
        rhyme_scheme: str | None = None,
        syllables: int | None = None,
        limit: int = 3,
        min_hits: int = 3,
        fusion: str = "rrf",
    ) -> tuple[list[Hit], str]:
        """Search with form filters, loosening them until enough poems match.

        Returns at most `limit` hits (one stanza per poem) and the name of
        the filter level that produced them.
        """
        hits: list[Hit] = []
        level = "none"
        for level, kwargs in relaxation_ladder(n_lines, rhyme_scheme, syllables):
            raw = self.search(
                dense,
                sparse,
                form_filter(**kwargs),
                limit=max(limit, min_hits) * 5,
                fusion=fusion,
            )
            hits = one_per_poem(raw)
            if len(hits) >= min(min_hits, limit) or level == "none":
                break
        return hits[:limit], level
