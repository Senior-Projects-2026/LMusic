"""Contract test for the MCP tool that exposes retrieval
(tool_retrieve_examples in src/mcp_server.py). Offline: the retriever behind
retrieve_context is replaced by an in-memory one. Skipped until the tool is
registered on the server."""

import asyncio
import json

import pytest
from qdrant_client import QdrantClient

from src.rag import retriever as rag_retriever
from src.rag.config import Settings, chunk_layout
from src.rag.embeddings import FakeEmbedder
from src.rag.indexer import index_stanzas
from src.rag.llm import FakeLLM
from src.rag.schema import Stanza
from src.rag.sparse import BM25Encoder
from src.rag.store import StanzaStore

mcp_server = pytest.importorskip("src.mcp_server")


def tool_names():
    return {t.name for t in asyncio.run(mcp_server.mcp.list_tools())}


pytestmark = pytest.mark.skipif(
    "tool_retrieve_examples" not in tool_names(),
    reason="tool_retrieve_examples not registered in src/mcp_server.py yet",
)


def grades(messages, schema):
    text = messages[-1]["content"]
    ids = [int(x.split("]")[0]) for x in text.split("[")[1:] if x[0].isdigit()]
    return json.dumps({"grades": [{"id": i, "score": 2} for i in ids]})


@pytest.fixture()
def in_memory_retriever(tmp_path, monkeypatch):
    settings = Settings(
        embed_dim=32,
        corpus_path=tmp_path / "stanzas.jsonl",
        bm25_params_path=tmp_path / "bm25.json",
    )
    client = QdrantClient(":memory:")
    texts = [
        "Ninge peste sat\nFulgii albi coboară",
        "Marea albastră cântă\nValuri lin se sparg",
        "Frunza cade grea\nVântul trist petrece",
        "Iubirea mea e dor\nȘi lacrimi în privire",
    ]
    stanzas = [
        Stanza(
            text=t,
            author="A",
            title=f"p{i}",
            poem_id=f"p{i}",
            stanza_idx=0,
            n_lines=2,
            syllables=[6, 6],
            syll_mean=6.0,
            rhyme_scheme="AB",
            source_url="u",
        )
        for i, t in enumerate(texts)
    ]
    for chunk in (None, 8):
        layout = chunk_layout(settings, chunk)
        bm25 = BM25Encoder.fit(texts)
        bm25.save(layout.bm25_params_path)
        store = StanzaStore(client, layout.collection, 32)
        store.create()
        index_stanzas(stanzas, store, FakeEmbedder(32), bm25)
    fake = rag_retriever.Retriever(settings, FakeEmbedder(32), FakeLLM(grades), client)
    monkeypatch.setattr(rag_retriever, "_default", fake)
    return fake


def call(arguments):
    raw = asyncio.run(mcp_server.mcp.call_tool("tool_retrieve_examples", arguments))
    if isinstance(raw, tuple):
        raw = raw[1]
    if isinstance(raw, list):
        raw = json.loads(raw[0].text)
    return raw


def test_tool_returns_examples(in_memory_retriever):
    out = call(
        {
            "query": "ninge peste sat",
            "strategy": "evaluator",
            "chunk_size": 8,
            "top_k": 2,
        }
    )
    examples = out["result"] if isinstance(out, dict) and "result" in out else out
    assert isinstance(examples, list) and 1 <= len(examples) <= 2
    assert "text" in examples[0] and "author" in examples[0]
