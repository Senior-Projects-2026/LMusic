"""Build the Qdrant index from the annotated corpus.

    python -m src.rag.indexer --recreate                  # stanza, 2, 4, 8 lines
    python -m src.rag.indexer --chunks stanza --recreate  # natural stanzas only
    python -m src.rag.indexer --limit 200                 # quick test

Each chunking gets its own folder, data/qdrant/<collection>/. Stop the MCP
server first: Qdrant local mode lets only one process open a folder.
Re-running is safe: point ids are stable, so stanzas are overwritten, not
duplicated.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterator, Sequence

from src.rag.config import (
    CHUNK_SIZES,
    ChunkLayout,
    Settings,
    chunk_layout,
    get_settings,
)
from src.rag.embeddings import Embedder, LMStudioEmbedder
from src.rag.schema import Stanza
from src.rag.sparse import BM25Encoder
from src.rag.store import StanzaStore, open_local


def read_corpus(path: Path, limit: int | None = None) -> list[Stanza]:
    stanzas = []
    with path.open(encoding="utf-8") as fin:
        for row in fin:
            if row.strip():
                stanzas.append(Stanza.from_payload(json.loads(row)))
            if limit and len(stanzas) >= limit:
                break
    return stanzas


def batches(items: Sequence, size: int) -> Iterator[Sequence]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def index_stanzas(
    stanzas: Sequence[Stanza],
    store: StanzaStore,
    embedder: Embedder,
    bm25: BM25Encoder,
    batch_size: int = 64,
    progress: bool = False,
) -> int:
    done = 0
    started = time.time()
    for batch in batches(stanzas, batch_size):
        texts = [s.text for s in batch]
        dense = embedder.embed_documents(texts)
        sparse = [bm25.encode_document(t) for t in texts]
        done += store.upsert(batch, dense, sparse)
        if progress:
            rate = done / max(time.time() - started, 1e-6)
            print(f"\r  {done}/{len(stanzas)} stanzas ({rate:.0f}/s)", end="")
    if progress:
        print()
    return done


class CachingEmbedder:
    """Reuses vectors for texts already embedded in this run.

    A 4-line window is often the same text as a natural stanza, so building
    several chunkings in one run saves many embedding calls.
    """

    def __init__(self, inner: Embedder):
        self.inner = inner
        self.dim = inner.dim
        self.cache: dict[str, list[float]] = {}

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            self.cache.update(zip(missing, self.inner.embed_documents(missing)))
        return [self.cache[t] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(text)


def build_one(
    settings: Settings,
    layout: ChunkLayout,
    embedder: Embedder,
    recreate: bool,
    limit: int | None,
    batch_size: int,
    client=None,
) -> None:
    stanzas = read_corpus(layout.corpus_path, limit)
    if not stanzas:
        raise SystemExit(f"no chunks in {layout.corpus_path}; run annotate first")
    print(f"[{layout.collection}] {len(stanzas)} chunks from {layout.corpus_path}")
    bm25 = BM25Encoder.fit([s.text for s in stanzas])
    bm25.save(layout.bm25_params_path)
    own_client = client is None
    client = client or open_local(layout.qdrant_path)
    try:
        store = StanzaStore(client, layout.collection, settings.embed_dim)
        store.create(recreate=recreate)
        index_stanzas(stanzas, store, embedder, bm25, batch_size, progress=True)
        print(f"[{layout.collection}] {store.count()} points in {layout.qdrant_path}")
    finally:
        if own_client:
            client.close()


def build(
    settings: Settings,
    chunks: Sequence[int | None],
    recreate: bool,
    limit: int | None,
    batch_size: int,
) -> None:
    embedder = CachingEmbedder(LMStudioEmbedder(settings))
    embedder.embed_query("test")  # fail fast if LM Studio is not ready
    for chunk in chunks:
        layout = chunk_layout(settings, chunk)
        build_one(settings, layout, embedder, recreate, limit, batch_size)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index the corpus into Qdrant.")
    parser.add_argument(
        "--chunks",
        nargs="*",
        default=["stanza", *map(str, CHUNK_SIZES)],
        help="which chunkings to index (default: stanza 2 4 8)",
    )
    parser.add_argument(
        "--recreate", action="store_true", help="delete and rebuild the collections"
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    chunks = [None if c == "stanza" else int(c) for c in args.chunks]
    build(get_settings(), chunks, args.recreate, args.limit, args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
