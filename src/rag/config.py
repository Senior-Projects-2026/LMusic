"""Settings for the RAG pipeline, read from environment variables.

Every value has a default that works with a local LM Studio server and a
local Qdrant folder, so nothing has to be set for development.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

EMBED_KINDS = ("bge-m3", "qwen3", "e5-instruct")


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: str = "lm-studio"
    chat_model: str = "lmusic-chat"
    embed_model: str = "lmusic-embed"
    embed_kind: str = "bge-m3"
    embed_dim: int = 1024
    http_timeout: float = 120.0
    qdrant_path: Path = Path("data/qdrant")
    collection: str = "stanzas"
    corpus_path: Path = Path("data/corpus/stanzas.jsonl")
    bm25_params_path: Path = Path("data/corpus/bm25_params.json")

    def __post_init__(self) -> None:
        if self.embed_kind not in EMBED_KINDS:
            raise ValueError(
                f"LMUSIC_EMBED_KIND must be one of {EMBED_KINDS}, "
                f"got {self.embed_kind!r}"
            )
        if self.embed_dim <= 0:
            raise ValueError("LMUSIC_EMBED_DIM must be positive")


def load_env_file(path: str | Path = ".env") -> None:
    """Load a local .env file if python-dotenv is installed.

    Variables already set in the shell win over the file.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(path, override=False)


def get_settings() -> Settings:
    """Build settings from the environment (and a local .env file)."""
    load_env_file()
    return Settings(
        llm_base_url=_env("LMUSIC_LLM_BASE_URL", Settings.llm_base_url),
        llm_api_key=_env("LMUSIC_LLM_API_KEY", Settings.llm_api_key),
        chat_model=_env("LMUSIC_CHAT_MODEL", Settings.chat_model),
        embed_model=_env("LMUSIC_EMBED_MODEL", Settings.embed_model),
        embed_kind=_env("LMUSIC_EMBED_KIND", Settings.embed_kind),
        embed_dim=int(_env("LMUSIC_EMBED_DIM", str(Settings.embed_dim))),
        http_timeout=float(_env("LMUSIC_HTTP_TIMEOUT", str(Settings.http_timeout))),
        qdrant_path=Path(_env("LMUSIC_QDRANT_PATH", str(Settings.qdrant_path))),
        collection=_env("LMUSIC_COLLECTION", Settings.collection),
        corpus_path=Path(_env("LMUSIC_CORPUS_PATH", str(Settings.corpus_path))),
        bm25_params_path=Path(
            _env("LMUSIC_BM25_PARAMS", str(Settings.bm25_params_path))
        ),
    )


CHUNK_SIZES = (2, 4, 8)


@dataclass(frozen=True)
class ChunkLayout:
    """Where the corpus, BM25 parameters and collection of one chunking live.

    Every chunking has its own Qdrant folder (data/qdrant/<collection>/), so
    a process loads into memory only the chunking it uses.

    chunk_size None means natural stanzas (blank-line separated); 2, 4 or 8
    means fixed windows of that many consecutive lines of a poem.
    """

    chunk_size: int | None
    corpus_path: Path
    bm25_params_path: Path
    collection: str
    qdrant_path: Path


def chunk_layout(settings: Settings, chunk_size: int | None = None) -> ChunkLayout:
    if chunk_size is None:
        return ChunkLayout(
            None,
            settings.corpus_path,
            settings.bm25_params_path,
            settings.collection,
            settings.qdrant_path / settings.collection,
        )
    if chunk_size not in CHUNK_SIZES:
        raise ValueError(f"chunk_size must be None or one of {CHUNK_SIZES}")
    folder = settings.corpus_path.parent
    name = f"chunks_{chunk_size}"
    collection = f"{settings.collection}_{name}"
    return ChunkLayout(
        chunk_size,
        folder / f"{name}.jsonl",
        folder / f"bm25_params_{name}.json",
        collection,
        settings.qdrant_path / collection,
    )
