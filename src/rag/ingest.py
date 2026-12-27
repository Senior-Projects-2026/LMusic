"""Add new texts to the search index without rebuilding it.

    python -m src.rag.ingest song.txt --title "Cântec" --author "Ana"
    python -m src.rag.ingest --list
    python -m src.rag.ingest --remove --title "Cântec" --author "Ana"
    python -m src.rag.ingest --restore     # after `indexer --recreate`

The text is split into stanzas (blank lines and labels such as [Refren]),
annotated like the corpus and added to the natural stanzas and the 8-line
chunks, the two indexes used by the retriever and the agent. Use --chunks for
others: each one is loaded into memory, and all four need about 6 GB.
Adding the same title and author again replaces the earlier version.

Added texts are kept in data/raw/user/poems.jsonl, which git ignores. The
corpus files and BM25 parameters in data/corpus/ never change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any, Sequence

from qdrant_client import models

from src.ingest_data import split_stanzas
from src.rag.annotate import annotate_poem, rolex_tail_function
from src.rag.config import CHUNK_SIZES, Settings, chunk_layout, get_settings
from src.rag.embeddings import Embedder, EmbeddingError, LMStudioEmbedder
from src.rag.indexer import CachingEmbedder, index_stanzas
from src.rag.schema import Stanza
from src.rag.sparse import BM25Encoder, normalize
from src.rag.store import StanzaStore, StoreError, open_local

USER_TEXTS = Path("data/raw/user/poems.jsonl")
LOCK_WAIT_S = 15.0
DEFAULT_CHUNKS = (None, 8)  # None = natural stanzas


def text_id(title: str, author: str) -> str:
    """Stable id. The hash keeps "Fata" and "Fată" apart."""
    name = normalize(" ".join(f"{author} / {title}".split()))
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", plain).strip("-")
    return f"user/{slug}-{hashlib.sha256(name.encode()).hexdigest()[:8]}"


def load_texts(path: Path = USER_TEXTS) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(row) for row in rows if row.strip()]


def save_texts(texts: Sequence[dict[str, Any]], path: Path = USER_TEXTS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    rows = (json.dumps(text, ensure_ascii=False) + "\n" for text in texts)
    tmp.write_text("".join(rows), encoding="utf-8")
    os.replace(tmp, path)


def make_chunks(poem: dict[str, Any], chunk_size: int | None, rolex) -> list[Stanza]:
    today = date.today().isoformat()
    records = list(annotate_poem(poem, rolex, today, chunk_size))
    if not records:
        # Shorter than one window: index the whole text, so that searches on
        # 8-line chunks (the agent's default) can still find it.
        whole = {**poem, "stanzas": [[x for s in poem["stanzas"] for x in s]]}
        records = list(annotate_poem(whole, rolex, today, None))
    return [Stanza.from_payload(record) for record in records]


def _write(
    settings: Settings,
    chunk_size: int | None,
    ids: Sequence[str],
    chunks: Sequence[Stanza],
    embedder: Embedder | None,
    client=None,
) -> bool:
    """Replace the points of `ids` with `chunks`. False if not indexed yet."""
    layout = chunk_layout(settings, chunk_size)
    if client is None and not layout.qdrant_path.exists():
        return False
    db = client or open_local(layout.qdrant_path, LOCK_WAIT_S)
    try:
        if not db.collection_exists(layout.collection):
            return False
        # Delete first: the earlier version may have had more stanzas.
        old = models.FieldCondition(key="poem_id", match=models.MatchAny(any=list(ids)))
        db.delete(
            layout.collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=[old])),
        )
        if chunks and embedder is not None:
            store = StanzaStore(db, layout.collection, settings.embed_dim)
            bm25 = BM25Encoder.load(layout.bm25_params_path)
            index_stanzas(chunks, store, embedder, bm25)
        return True
    finally:
        if client is None:
            db.close()


def index_texts(
    poems: Sequence[dict[str, Any]],
    settings: Settings,
    embedder: Embedder,
    client=None,
) -> dict[str, int]:
    """Index prepared texts, each in its own `chunks`. Returns chunk counts."""
    rolex = rolex_tail_function()
    plan: dict[int | None, tuple[list[str], list[Stanza]]] = {}
    for size in (None, *CHUNK_SIZES):
        group = [p for p in poems if size in p["chunks"]]
        if group:
            chunks = [c for p in group for c in make_chunks(p, size, rolex)]
            plan[size] = ([p["poem_id"] for p in group], chunks)
    cached = CachingEmbedder(embedder)
    # Embed everything first: if LM Studio is down, the index is not touched.
    for _, chunks in plan.values():
        cached.embed_documents([c.text for c in chunks])
    added = {}
    for size, (ids, chunks) in plan.items():
        if _write(settings, size, ids, chunks, cached, client):
            added[chunk_layout(settings, size).collection] = len(chunks)
    if not added:
        raise StoreError("no index found; run `python -m src.rag.indexer --recreate`")
    return added


def ingest_text(
    text: str,
    title: str,
    author: str = "necunoscut",
    source_url: str = "",
    license: str = "user-provided",
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    texts_path: Path = USER_TEXTS,
    chunks: Sequence[int | None] = DEFAULT_CHUNKS,
    client=None,
) -> dict[str, int]:
    """Add one text to the index and remember it for `--restore`."""
    if not title.strip():
        raise ValueError("title is empty")
    settings = settings or get_settings()
    poem_id, texts = text_id(title, author), load_texts(texts_path)
    # Also update the chunkings that hold an earlier version.
    earlier = {c for t in texts if t["poem_id"] == poem_id for c in t["chunks"]}
    wanted = earlier | set(chunks)
    poem = {
        "poem_id": poem_id,
        "author": author.strip() or "necunoscut",
        "title": title.strip(),
        "source_url": source_url,
        "license": license,
        "stanzas": [stanza.split("\n") for stanza in split_stanzas(text)],
        "chunks": [size for size in (None, *CHUNK_SIZES) if size in wanted],
    }
    if not make_chunks(poem, None, None):
        raise ValueError(
            "no usable stanza: a stanza needs 2-12 lines of at most 90 characters, "
            "and stanzas are separated by blank lines"
        )
    embedder = embedder or LMStudioEmbedder(settings)
    added = index_texts([poem], settings, embedder, client)
    save_texts([*(t for t in texts if t["poem_id"] != poem_id), poem], texts_path)
    return added


def remove_text(
    title: str,
    author: str = "necunoscut",
    settings: Settings | None = None,
    texts_path: Path = USER_TEXTS,
    client=None,
) -> bool:
    """Remove an added text. Corpus poems cannot be removed this way."""
    settings = settings or get_settings()
    texts, poem_id = load_texts(texts_path), text_id(title, author)
    entry = next((t for t in texts if t["poem_id"] == poem_id), None)
    if entry is None:
        return False
    for size in entry["chunks"]:
        _write(settings, size, [poem_id], [], None, client)
    save_texts([t for t in texts if t["poem_id"] != poem_id], texts_path)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Add texts to the search index.")
    parser.add_argument("file", type=Path, nargs="?", help="UTF-8 .txt file")
    parser.add_argument("--title")
    parser.add_argument("--author", default="necunoscut")
    parser.add_argument("--source", default="", help="optional source URL")
    parser.add_argument("--license", default="user-provided")
    parser.add_argument(
        "--chunks",
        nargs="+",
        choices=["stanza", *map(str, CHUNK_SIZES)],
        default=["stanza", "8"],
        help="indexes to add the text to (default: stanza 8)",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true", help="show added texts")
    action.add_argument("--remove", action="store_true", help="remove one text")
    action.add_argument(
        "--restore", action="store_true", help="add all saved texts back"
    )
    args = parser.parse_args(argv)
    try:
        if args.list:
            for text in load_texts():
                count = len(text["stanzas"])
                print(f"{text['title']} ({text['author']}): {count} stanzas")
            return 0
        if args.restore:
            texts = load_texts()
            if not texts:
                print("No saved texts.")
                return 0
            settings = get_settings()
            added = index_texts(texts, settings, LMStudioEmbedder(settings))
        elif not args.title:
            parser.error("--title is required")
        elif args.remove:
            found = remove_text(args.title, args.author)
            print("Removed." if found else "No added text with this title and author.")
            return 0 if found else 1
        elif not args.file:
            parser.error("a .txt file is required")
        else:
            text = args.file.read_text(encoding="utf-8-sig")
            added = ingest_text(
                text,
                args.title,
                args.author,
                args.source,
                args.license,
                chunks=[None if c == "stanza" else int(c) for c in args.chunks],
            )
    except (EmbeddingError, OSError, StoreError, ValueError) as exc:
        parser.exit(1, f"Failed: {exc}\n")
    for collection, count in added.items():
        print(f"{collection}: {count} chunks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
