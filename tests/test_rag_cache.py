"""Offline tests for the frozen RAG context cache (Experiment 3) and for
sharing one Qdrant folder between processes."""

import inspect
import json
import sys
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from src.rag.cache import (
    audit,
    load_cached_retriever,
    normalize_prompt,
    strictest_level,
)
from src.rag.config import Settings, chunk_layout
from src.rag.embeddings import FakeEmbedder
from src.rag.indexer import index_stanzas
from src.rag.llm import FakeLLM
from src.rag.retriever import Retriever
from src.rag.schema import Stanza
from src.rag.sparse import BM25Encoder
from src.rag.store import StanzaStore, StoreError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cache_rag_contexts as crc  # noqa: E402

TEXTS = {
    "mare": "Marea albastră cântă\nValuri lin se sparg\nDorul meu de mare\n"
    "Plânge pe catarg",
    "iarna": "Ninge peste sat\nFulgii albi coboară\nGerul a-nghețat\nRâul de la moară",
    "iubire": "Iubirea mea e dor\nȘi lacrimi în privire\nMă stinge ca un nor\n"
    "Această amintire",
    "toamna": "Afară-i toamnă rece\nFrunza cade grea\nVântul trist petrece\n"
    "Prin grădina mea",
}
GOLDEN = [
    {
        "id": 1,
        "prompt": "4 versuri, rimă ABAB, 7 silabe: o strofă despre iarnă și ninsoare",
        "theme": "iarna",
        "expected_constraints": {
            "rhyme_scheme": "ABAB",
            "lines": 4,
            "syllables_per_line": 7,
        },
    },
    {
        "id": 2,
        "prompt": "Ceva despre dorul de mare",
        "theme": "mare",
        "expected_constraints": {},
    },
]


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


def build_index(settings, client, chunk_size=None):
    stanzas = [stanza(k, v) for k, v in TEXTS.items()]
    bm25 = BM25Encoder.fit([s.text for s in stanzas])
    layout = chunk_layout(settings, chunk_size)
    bm25.save(layout.bm25_params_path)
    store = StanzaStore(client, layout.collection, settings.embed_dim)
    store.create()
    index_stanzas(stanzas, store, FakeEmbedder(settings.embed_dim), bm25)


def all_useful(messages, schema):
    text = messages[-1]["content"]
    ids = [int(x.split("]")[0]) for x in text.split("[")[1:] if x[0].isdigit()]
    return json.dumps({"grades": [{"id": i, "score": 2} for i in ids]})


@pytest.fixture()
def settings(tmp_path):
    return Settings(
        embed_dim=32,
        qdrant_path=tmp_path / "qdrant",
        corpus_path=tmp_path / "corpus" / "stanzas.jsonl",
        bm25_params_path=tmp_path / "corpus" / "bm25.json",
    )


# ------------------------------------------------------------ cache script


def test_cache_script_builds_resumes_and_audits(settings, tmp_path, monkeypatch):
    settings.corpus_path.parent.mkdir(parents=True)
    client = QdrantClient(":memory:")
    build_index(settings, client, chunk_size=8)
    calls = []

    def fake_from_settings(s=None, hold_open=None):
        calls.append(1)
        return Retriever(settings, FakeEmbedder(32), FakeLLM(all_useful), client)

    monkeypatch.setattr(Retriever, "from_settings", staticmethod(fake_from_settings))
    dataset, output = tmp_path / "golden.json", tmp_path / "cache.json"
    dataset.write_text(json.dumps(GOLDEN, ensure_ascii=False), encoding="utf-8")

    assert (
        crc.main(["--dataset", str(dataset), "--output", str(output), "--limit", "1"])
        == 0
    )
    data = json.loads(output.read_text(encoding="utf-8"))
    assert [it["id"] for it in data["items"]] == [1]
    assert data["config"]["strategy"] == "evaluator"
    assert data["config"]["chunk_size"] == 8

    # second run continues with the missing prompt only
    assert crc.main(["--dataset", str(dataset), "--output", str(output)]) == 0
    data = json.loads(output.read_text(encoding="utf-8"))
    assert [it["id"] for it in data["items"]] == [1, 2]
    first = data["items"][0]
    assert len(first["examples"]) == 3
    assert set(first["examples"][0]) >= {
        "text",
        "author",
        "title",
        "n_lines",
        "rhyme_scheme",
        "syllables",
        "score",
    }
    assert set(first["trace"]) >= {
        "query",
        "filter_level",
        "llm_calls",
        "latency_ms",
        "no_relevant_examples",
    }
    assert first["trace"]["query"].endswith("o strofă despre iarnă și ninsoare")
    assert data["audit"]["prompts"] == 2

    # a different configuration must not be mixed into the same file
    with pytest.raises(SystemExit):
        crc.main(
            ["--dataset", str(dataset), "--output", str(output), "--chunk-size", "4"]
        )
    assert crc.main(["--output", str(output), "--audit-only"]) == 0


# ------------------------------------------------------------ loader


def make_cache(tmp_path):
    data = {
        "config": {"strategy": "evaluator", "chunk_size": 8, "top_k": 3},
        "items": [
            {
                "id": 1,
                "prompt": GOLDEN[0]["prompt"],
                "constraints": GOLDEN[0]["expected_constraints"],
                "examples": [
                    {
                        "text": f"strofa {i}",
                        "author": "A",
                        "title": "T",
                        "n_lines": 8,
                        "rhyme_scheme": "ABABCDCD",
                        "syllables": [8] * 8,
                        "score": 0.5,
                    }
                    for i in range(3)
                ],
                "trace": {
                    "filter_level": "none",
                    "llm_calls": 1,
                    "latency_ms": 900,
                    "no_relevant_examples": False,
                },
            },
        ],
    }
    path = tmp_path / "cache.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_cached_retriever_matches_agent_signature(tmp_path):
    fn = load_cached_retriever(make_cache(tmp_path))
    params = inspect.signature(fn).parameters
    assert {"strategy", "chunk_size", "top_k"} <= set(params)
    # extra spaces / cedilla diacritics in the prompt still find the entry
    prompt = "  " + GOLDEN[0]["prompt"].replace("ș", "ş") + " "
    examples = fn(prompt, strategy="llm_evaluator", chunk_size=8, top_k=2)
    assert [e["text"] for e in examples] == ["strofa 0", "strofa 1"]
    examples[0]["text"] = "changed"  # callers get copies
    assert fn(prompt, strategy="evaluator", chunk_size=8)[0]["text"] == "strofa 0"


def test_cached_retriever_refuses_mismatches(tmp_path):
    fn = load_cached_retriever(make_cache(tmp_path))
    with pytest.raises(ValueError, match="chunk_size=4"):
        fn(GOLDEN[0]["prompt"], strategy="evaluator", chunk_size=4)
    with pytest.raises(KeyError):
        fn("un prompt care nu e în cache", strategy="evaluator", chunk_size=8)


def test_cache_module_needs_no_qdrant():
    """Darius runs the agent on Colab without qdrant-client."""
    source = Path("src/rag/cache.py").read_text(encoding="utf-8")
    imports = [ln for ln in source.splitlines() if ln.startswith(("import", "from"))]
    assert imports and not any(
        "qdrant" in ln or "src.rag.store" in ln for ln in imports
    )


# ------------------------------------------------------------ audit


def test_strictest_level():
    assert (
        strictest_level({"lines": 4, "rhyme_scheme": "ABAB", "syllables_per_line": 8})
        == "lines+rhyme+syllables"
    )
    assert strictest_level({"lines": 4}) == "lines"
    assert strictest_level({}) == "none"


def test_audit_numbers():
    items = [
        {
            "id": 1,
            "prompt": "o strofă despre iarnă",
            "constraints": {
                "lines": 4,
                "rhyme_scheme": "ABAB",
                "syllables_per_line": 8,
            },
            "examples": [
                {
                    "text": "a\nb",
                    "n_lines": 8,
                    "rhyme_scheme": "ABABCDCD",
                    "syllables": [9] * 8,
                },
                {
                    "text": "a\nb",
                    "n_lines": 4,
                    "rhyme_scheme": "ABAB",
                    "syllables": [7] * 4,
                },
                {"text": " ", "n_lines": 4, "rhyme_scheme": "ABAB", "syllables": [8]},
            ],
            "trace": {"filter_level": "none", "llm_calls": 1, "latency_ms": 1000},
        },
        {
            "id": 2,
            "prompt": "dorul de mare albastră",
            "constraints": {},
            "examples": [
                {"text": "Dorul de mare albastră", "n_lines": 1, "syllables": [8]}
            ],
            "trace": {
                "filter_level": "none",
                "llm_calls": 3,
                "latency_ms": 3000,
                "no_relevant_examples": False,
            },
        },
    ]
    report = audit(items)
    assert report["relaxed_filter_pct"] == 50.0  # only prompt 1 was relaxed
    assert report["mean_abs_syllable_diff"] == 1.0  # |9-8| and |7-8|
    assert report["examples_with_requested_lines_pct"] == 50.0
    assert report["examples_with_requested_scheme_pct"] == 50.0
    assert report["empty_examples"] == [1]
    assert report["duplicate_examples"] == [1]
    assert report["close_to_prompt"] == [{"id": 2, "overlap": 1.0}]
    assert report["avg_llm_calls"] == 2
    assert normalize_prompt(" A  b ") == "a b"


# ------------------------------------------------------------ shared folder


def test_hold_open_false_lets_two_processes_share_the_index(settings):
    layout = chunk_layout(settings)
    client = QdrantClient(path=str(layout.qdrant_path))
    build_index(settings, client)
    client.close()

    def retriever(hold_open):
        return Retriever(
            settings,
            FakeEmbedder(32),
            FakeLLM(all_useful),
            hold_open=hold_open,
            lock_wait_s=1.0,
        )

    a, b = retriever(False), retriever(False)
    for _ in range(2):  # alternate: each releases the folder after its search
        assert a.retrieve("ninge peste sat").hits
        assert b.retrieve("dorul de mare").hits

    holder = retriever(True)
    holder.retrieve("ninge")
    try:
        with pytest.raises(StoreError, match="LMUSIC_QDRANT_HOLD=0"):
            retriever(False).retrieve("mare")
    finally:
        holder.close()
