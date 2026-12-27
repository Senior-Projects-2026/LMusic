"""Offline tests for adding texts to an existing index."""

import pytest

from src.rag import ingest
from src.rag.config import CHUNK_SIZES, Settings, chunk_layout
from src.rag.embeddings import EmbeddingError, FakeEmbedder
from src.rag.indexer import index_stanzas
from src.rag.llm import FakeLLM
from src.rag.retriever import Retriever
from src.rag.schema import Stanza
from src.rag.sparse import BM25Encoder
from src.rag.store import StanzaStore, open_local

SONG = """[Strofa 1]
Bicicleta mea albastră
Stă rezemată de fereastră
Și roata ei se tot învârte
Pe drumul către munte

[Refren]
Pedalez spre dimineață
Cu vântul rece pe față
Bicicleta mea cea veche
Nu are pereche
"""
SIZES = (None, *CHUNK_SIZES)


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("LMUSIC_ROLEX_PATH", str(tmp_path / "missing.txt"))
    s = Settings(
        embed_dim=64,
        qdrant_path=tmp_path / "qdrant",
        corpus_path=tmp_path / "corpus" / "stanzas.jsonl",
        bm25_params_path=tmp_path / "corpus" / "bm25.json",
    )
    texts = [
        "Marea albastră cântă\nValuri lin se sparg",
        "Ninge peste sat\nFulgii albi coboară",
        "Codrul verde mă cheamă\nFrunza cade lin",
    ]
    corpus = [
        Stanza(t, "Autor", f"p{i}", f"p{i}", 0, 2, [7, 5], 6.0, "AB", "u")
        for i, t in enumerate(texts)
    ]
    for size in SIZES:  # a separate folder per chunking, as in the project
        layout = chunk_layout(s, size)
        bm25 = BM25Encoder.fit(texts)
        bm25.save(layout.bm25_params_path)
        client = open_local(layout.qdrant_path)
        store = StanzaStore(client, layout.collection, 64)
        store.create()
        index_stanzas(corpus, store, FakeEmbedder(64), bm25)
        client.close()
    return s


@pytest.fixture()
def saved(tmp_path):
    return tmp_path / "user" / "poems.jsonl"


def add(settings, saved, text=SONG, chunks=SIZES):
    return ingest.ingest_text(
        text,
        "Bicicleta",
        "Matei",
        settings=settings,
        embedder=FakeEmbedder(64),
        texts_path=saved,
        chunks=chunks,
    )


def counts(settings):
    out = []
    for size in SIZES:
        layout = chunk_layout(settings, size)
        client = open_local(layout.qdrant_path)
        out.append(client.count(layout.collection).count)
        client.close()
    return out


def search(settings, query, chunk_size=None):
    retriever = Retriever(
        settings, FakeEmbedder(64), FakeLLM(lambda m, s: "{}"), hold_open=False
    )
    return retriever.retrieve(query, chunk_size=chunk_size, top_k=1).hits[0].stanza


@pytest.mark.parametrize("chunk_size", SIZES)
def test_added_text_is_found_in_every_chunking(settings, saved, chunk_size):
    before = chunk_layout(settings).bm25_params_path.read_text()
    added = add(settings, saved)
    assert added == {
        "stanzas": 2,
        "stanzas_chunks_2": 4,
        "stanzas_chunks_4": 2,
        "stanzas_chunks_8": 1,
    }
    hit = search(settings, "bicicleta spre munte", chunk_size)
    assert (hit.title, hit.author, hit.license) == (
        "Bicicleta",
        "Matei",
        "user-provided",
    )
    assert "[" not in hit.text and len(hit.syllables) == hit.n_lines
    assert chunk_layout(settings).bm25_params_path.read_text() == before


def test_short_text_is_found_with_eight_line_chunks(settings, saved):
    added = add(settings, saved, "Bicicleta mea veche\nNu are pereche")
    assert added["stanzas_chunks_8"] == 1
    assert search(settings, "bicicleta", 8).title == "Bicicleta"


def test_same_title_replaces_older_version(settings, saved):
    add(settings, saved)
    add(settings, saved, "Trotineta mea e nouă\nMerge și când plouă")
    assert counts(settings) == [4, 4, 4, 4]  # 3 corpus poems + 1 chunk
    assert len(ingest.load_texts(saved)) == 1


def test_remove_and_restore(settings, saved):
    add(settings, saved)
    texts = ingest.load_texts(saved)
    assert ingest.remove_text("Bicicleta", "Matei", settings, saved)
    assert counts(settings) == [3, 3, 3, 3] and ingest.load_texts(saved) == []
    assert not ingest.remove_text("p0", "Autor", settings, saved)  # corpus is safe
    ingest.index_texts(texts, settings, FakeEmbedder(64))
    assert counts(settings) == [5, 7, 5, 4]


def test_ids_keep_diacritics_apart():
    assert ingest.text_id("Fata", "A") != ingest.text_id("Fată", "A")
    assert ingest.text_id("Ţara", "A") == ingest.text_id(" Țara ", "a")


def test_unusable_text_and_missing_index(settings, saved, tmp_path):
    with pytest.raises(ValueError, match="no usable stanza"):
        add(settings, saved, "un singur vers")
    empty = Settings(embed_dim=64, qdrant_path=tmp_path / "none")
    with pytest.raises(RuntimeError, match="indexer"):
        add(empty, saved)
    assert not saved.exists() and not (tmp_path / "none").exists()


def test_failed_embedding_leaves_index_untouched(settings, saved):
    class Down(FakeEmbedder):
        def embed_documents(self, texts):
            raise EmbeddingError("LM Studio is not running")

    with pytest.raises(EmbeddingError):
        ingest.ingest_text(
            SONG,
            "Bicicleta",
            "Matei",
            settings=settings,
            embedder=Down(64),
            texts_path=saved,
        )
    assert counts(settings) == [3, 3, 3, 3] and not saved.exists()


def test_default_chunkings_and_updates_reach_earlier_ones(settings, saved):
    add(settings, saved, chunks=ingest.DEFAULT_CHUNKS)
    assert counts(settings) == [5, 3, 3, 4]  # only stanzas and 8-line chunks
    add(settings, saved, chunks=(4,))
    assert ingest.load_texts(saved)[0]["chunks"] == [None, 4, 8]
    add(settings, saved, "Trotineta mea e nouă\nMerge și când plouă", chunks=(4,))
    assert counts(settings) == [4, 3, 4, 4]  # no stale stanzas left anywhere
    assert ingest.remove_text("Bicicleta", "Matei", settings, saved)
    assert counts(settings) == [3, 3, 3, 3]


def test_command_line(settings, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ingest, "get_settings", lambda: settings)
    monkeypatch.setattr(ingest, "LMStudioEmbedder", lambda s: FakeEmbedder(64))
    song = tmp_path / "song.txt"
    song.write_text(SONG, encoding="utf-8-sig")
    who = ["--title", "Bicicleta", "--author", "Matei"]
    assert ingest.main([str(song), *who]) == 0
    assert "stanzas_chunks_8: 1 chunks" in capsys.readouterr().out
    assert ingest.main(["--list"]) == 0
    assert "Bicicleta (Matei): 2 stanzas" in capsys.readouterr().out
    assert ingest.main(["--restore"]) == 0
    assert counts(settings) == [5, 3, 3, 4]
    assert ingest.main(["--remove", *who]) == 0
    assert ingest.main(["--remove", *who]) == 1
    with pytest.raises(SystemExit):
        ingest.main([str(song)])  # no title
