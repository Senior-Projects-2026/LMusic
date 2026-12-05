"""Offline tests for the three retrieval strategies (fake embedder and LLM,
in-memory Qdrant)."""

import json

import pytest
from qdrant_client import QdrantClient

from src.rag.config import Settings, chunk_layout
from src.rag.embeddings import FakeEmbedder
from src.rag.indexer import CachingEmbedder, index_stanzas
from src.rag.llm import FakeLLM
from src.rag.retriever import Retriever, format_examples
from src.rag.schema import Stanza
from src.rag.sparse import BM25Encoder
from src.rag.store import StanzaStore

POEMS = {
    "mare": "Marea albastră cântă\nValuri lin se sparg\n"
    "Dorul meu de mare\nPlânge pe catarg",
    "codru": "Codrul verde mă cheamă\nFrunza cade lin\n"
    "Izvorul mă recheamă\nLa un drum senin",
    "iarna": "Ninge peste sat\nFulgii albi coboară\nGerul a-nghețat\nRâul de la moară",
    "iubire": "Iubirea mea e dor\nȘi lacrimi în privire\n"
    "Mă stinge ca un nor\nAceastă amintire",
    "toamna": "Afară-i toamnă rece\nFrunza cade grea\n"
    "Vântul trist petrece\nPrin grădina mea",
}


def stanza(poem_id, text):
    lines = text.split("\n")
    return Stanza(
        text=text,
        author="Autor",
        title=poem_id,
        poem_id=poem_id,
        stanza_idx=0,
        n_lines=len(lines),
        syllables=[7] * len(lines),
        syll_mean=7.0,
        rhyme_scheme="ABAB",
        source_url=f"https://ro.wikisource.org/wiki/{poem_id}",
    )


@pytest.fixture()
def settings(tmp_path):
    return Settings(
        embed_dim=64,
        corpus_path=tmp_path / "stanzas.jsonl",
        bm25_params_path=tmp_path / "bm25.json",
    )


@pytest.fixture()
def client(settings):
    client = QdrantClient(":memory:")
    stanzas = [stanza(k, v) for k, v in POEMS.items()]
    bm25 = BM25Encoder.fit([s.text for s in stanzas])
    layout = chunk_layout(settings)
    bm25.save(layout.bm25_params_path)
    store = StanzaStore(client, layout.collection, 64)
    store.create()
    index_stanzas(stanzas, store, FakeEmbedder(64), bm25)
    return client


def make(settings, client, responder=None):
    llm = FakeLLM(responder or (lambda m, s: "{}"))
    return Retriever(settings, FakeEmbedder(64), llm, client), llm


# ------------------------------------------------------------ standard


def test_standard_uses_no_llm(settings, client):
    retriever, llm = make(settings, client)
    result = retriever.retrieve("dorul de mare și valuri", top_k=2)
    assert result.hits[0].stanza.poem_id == "mare"
    assert len(result.hits) == 2 and llm.calls == []
    assert result.trace["llm_calls"] == 0 and "latency_ms" in result.trace


def test_standard_relaxes_impossible_form(settings, client):
    retriever, _ = make(settings, client)
    result = retriever.retrieve("iarna", n_lines=6, rhyme_scheme="AABBCC")
    assert result.trace["filter_level"] == "none" and len(result.hits) == 3


def test_unknown_strategy_and_empty_query(settings, client):
    retriever, _ = make(settings, client)
    with pytest.raises(ValueError):
        retriever.retrieve("x", strategy="magic")
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


def test_missing_chunk_collection_has_clear_error(settings, client):
    retriever, _ = make(settings, client)
    with pytest.raises(RuntimeError, match="--chunks 4"):
        retriever.retrieve("mare", chunk_size=4)


# ------------------------------------------------------------ hyde


def test_hyde_searches_with_hypothetical_stanzas(settings, client):
    def responder(messages, schema):
        assert "4 versuri" in messages[-1]["content"]
        return json.dumps({"stanzas": ["Ninge, fulgi coboară\nGerul peste sat"]})

    retriever, llm = make(settings, client, responder)
    result = retriever.retrieve("o seară liniștită", "hyde", n_lines=4)
    assert result.hits[0].stanza.poem_id == "iarna"
    assert result.trace["hypotheses"] and result.trace["llm_calls"] == 1
    assert llm.calls[0]["temperature"] == 0.7


def test_hyde_falls_back_to_standard(settings, client):
    retriever, _ = make(settings, client, lambda m, s: "nu știu")
    result = retriever.retrieve("dorul de mare", "hyde")
    assert result.trace["fallback"].startswith("standard")
    assert result.hits[0].stanza.poem_id == "mare"


# ------------------------------------------------------------ evaluator


def grades_for(useful_ids):
    def responder(messages, schema):
        text = messages[-1]["content"]
        if "grades" not in text:
            return json.dumps({"query": "iarnă ninsoare ger fulgi"})
        ids = [int(x.split("]")[0]) for x in text.split("[")[1:] if x[0].isdigit()]
        poems = {}
        for i in ids:
            block = text.split(f"[{i}] ")[1].split("\n")[0]
            poems[i] = block
        return json.dumps(
            {
                "grades": [
                    {
                        "id": i,
                        "score": 2 if any(u in poems[i] for u in useful_ids) else 0,
                    }
                    for i in ids
                ]
            }
        )

    return responder


def test_evaluator_keeps_only_useful_candidates(settings, client):
    retriever, llm = make(settings, client, grades_for(["Ninge", "Afară"]))
    result = retriever.retrieve("anotimpuri reci", "evaluator", top_k=3)
    ids = {h.stanza.poem_id for h in result.hits}
    assert ids == {"iarna", "toamna"}
    assert result.trace["llm_calls"] == 1 and len(llm.calls) == 1


def test_evaluator_rewrites_query_once_then_gives_up(settings, client):
    retriever, llm = make(settings, client, grades_for([]))
    result = retriever.retrieve("ceva fără legătură", "evaluator")
    assert result.hits == [] and result.trace["no_relevant_examples"]
    assert result.trace["llm_calls"] == 3  # grade, rewrite, grade
    assert result.trace["rounds"][1]["query"] == "iarnă ninsoare ger fulgi"


def test_evaluator_survives_broken_llm(settings, client):
    retriever, _ = make(settings, client, lambda m, s: "eroare")
    result = retriever.retrieve("dorul de mare", "evaluator", top_k=2)
    assert len(result.hits) == 2 and "fallback" in result.trace


# ------------------------------------------------------------ helpers


def test_format_examples():
    from src.rag.schema import Hit, RetrievalResult

    s = stanza("mare", POEMS["mare"])
    text = format_examples(RetrievalResult("standard", [Hit(s, 1.0)]))
    assert text.startswith("Exemplul 1 (Autor, «mare»):\nMarea albastră")
    assert "Nu am găsit" in format_examples(RetrievalResult("standard", []))


def test_caching_embedder_embeds_each_text_once():
    class Counting(FakeEmbedder):
        calls = 0

        def embed_documents(self, texts):
            Counting.calls += len(texts)
            return super().embed_documents(texts)

    emb = CachingEmbedder(Counting(8))
    emb.embed_documents(["a b", "c d", "a b"])
    emb.embed_documents(["a b", "e f"])
    assert Counting.calls == 3


def test_trace_has_timings(settings, client):
    retriever, _ = make(settings, client, grades_for(["Ninge"]))
    result = retriever.retrieve("iarna", "evaluator")
    assert {"embed", "search", "llm"} <= set(result.trace["timings_ms"])


# ------------------------------------------------------------ agent contract


def test_llm_evaluator_alias(settings, client):
    retriever, _ = make(settings, client, grades_for(["Ninge"]))
    assert retriever.retrieve("iarna", "llm_evaluator").strategy == "evaluator"


@pytest.mark.parametrize(
    "prompt,expected",
    [
        (
            "4 versuri, rimă încrucișată, 8 silabe: un refren trist despre dor",
            "un refren trist despre dor",
        ),
        ("Strofă cu rimă AABB și 10 silabe pe vers despre mare", "Strofă despre mare"),
        ("ABAB", "ABAB"),  # nothing left -> keep the original
    ],
)
def test_clean_query_removes_form_words(prompt, expected):
    from src.rag.retriever import clean_query

    assert clean_query(prompt) == expected


def test_retrieve_context_returns_dicts_for_the_agent(settings, client, monkeypatch):
    import inspect

    from src.rag import retriever as module

    retriever, _ = make(settings, client)
    monkeypatch.setattr(module, "_default", retriever)
    examples = module.retrieve_context(
        "4 versuri despre dorul de mare", strategy="standard", top_k=2
    )
    assert isinstance(examples, list) and len(examples) == 2
    assert examples[0]["text"].startswith("Marea") and "author" in examples[0]
    assert {"strategy", "chunk_size", "top_k"} <= set(
        inspect.signature(module.retrieve_context).parameters
    )
    assert format_examples(examples).startswith("Exemplul 1")
    with_trace = module.retrieve_with_trace("dorul de mare")
    assert with_trace.trace["query"] == "dorul de mare"


def test_missing_index_folder_has_clear_error(tmp_path):
    settings = Settings(embed_dim=64, qdrant_path=tmp_path / "none")
    retriever = Retriever(settings, FakeEmbedder(64), FakeLLM(lambda m, s: "{}"))
    with pytest.raises(RuntimeError, match="indexer --chunks 8"):
        retriever.retrieve("mare", chunk_size=8)
