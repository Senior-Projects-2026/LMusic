"""Offline tests for corpus building: wikitext parsing, fetching, annotation
and indexing (no network, no LM Studio)."""

import json
import sys
from pathlib import Path

import httpx
import pytest
from qdrant_client import QdrantClient

from src.rag import annotate
from src.rag.embeddings import FakeEmbedder
from src.rag.indexer import index_stanzas, read_corpus
from src.rag.sparse import BM25Encoder
from src.rag.store import StanzaStore
from src.rag.wikitext import extract_stanzas

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fetch_wikisource as fw  # noqa: E402

PAGE = """{{Antet|titlu=Test|autor=Mihai Eminescu}}
Some prose before the poem.
<poem>
:A fost odată ca-n [[povești]],
A fost ca niciodată,<ref>Notă de subsol</ref>
Din rude mari {{SC|împărătești}},
O prea frumoasă ''fată''.

II.

'''Și''' era una la părinți
Și mândră-n toate cele,<br/>
Cum e Fecioara între sfinți
Și luna între stele.
<!-- comment -->
</poem>
{{Categorie|Poezii}}
<poem>
* * *
Pe lângă [[Plop|plopii]] fără soț
Adesea am trecut;
</poem>
"""


# ---------------------------------------------------------------- wikitext


def test_extract_stanzas_cleans_markup_and_splits():
    stanzas = extract_stanzas(PAGE)
    assert [len(s) for s in stanzas] == [4, 4, 2]
    first, second, third = stanzas
    assert first[0] == "A fost odată ca-n povești,"
    assert first[1] == "A fost ca niciodată,"
    assert first[3] == "O prea frumoasă fată."
    assert second[0] == "Și era una la părinți"
    assert second[1] == "Și mândră-n toate cele,"
    assert third[0] == "Pe lângă plopii fără soț"


def test_page_without_poem_has_no_stanzas():
    assert extract_stanzas("Doar proză, fără poezie.") == []


# ---------------------------------------------------------------- annotate


@pytest.mark.parametrize(
    "word,tail",
    [
        ("dor", "or"),
        ("iubire", "ire"),
        ("mare", "are"),
        ("senin", "in"),
        ("catarg", "arg"),
        ("împrăștiată", "ată"),
        ("toată", "ată"),
    ],
)
def test_spelling_tail(word, tail):
    assert annotate.spelling_tail(f"Un vers cu {word}!") == tail


def test_scheme_from_tails():
    assert annotate.scheme_from_tails(["or", "ire", "or", "ire"]) == "ABAB"
    assert annotate.scheme_from_tails(["a", "a", "b", "b"]) == "AABB"
    assert annotate.scheme_from_tails(["a", "", "a", ""]) == "ABAC"


def test_rhyme_scheme_prefers_rolex_when_all_resolved():
    lines = ["unu dor", "doi mare", "trei nor", "patru zare"]
    fake = {"dor": "o r", "nor": "o r", "mare": "a r e", "zare": "a r e"}
    scheme, verified = annotate.rhyme_scheme(
        lines, lambda line: fake.get(annotate.last_word(line), "")
    )
    assert (scheme, verified) == ("ABAB", True)


def test_rhyme_scheme_falls_back_to_spelling():
    lines = ["unu dor", "doi mare", "trei nor", "patru zare"]
    scheme, verified = annotate.rhyme_scheme(lines, lambda line: "")
    assert (scheme, verified) == ("ABAB", False)


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def poem(poem_id, stanzas):
    return {
        "poem_id": poem_id,
        "author": "Mihai Eminescu",
        "title": poem_id,
        "source_url": f"https://ro.wikisource.org/wiki/{poem_id}",
        "license": "public-domain",
        "stanzas": stanzas,
    }


STANZA = [
    "Codrul verde mă cheamă",
    "Frunza cade lin",
    "Izvorul mă recheamă",
    "La un drum senin",
]


def test_annotate_file_filters_and_deduplicates(tmp_path, monkeypatch):
    monkeypatch.setenv("LMUSIC_ROLEX_PATH", str(tmp_path / "missing.txt"))
    src, dst = tmp_path / "poems.jsonl", tmp_path / "corpus" / "stanzas.jsonl"
    write_jsonl(
        src,
        [
            poem("a", [STANZA, ["un singur vers"], ["x"] * 13]),
            poem("b", [STANZA]),  # same text as a/0 -> duplicate
        ],
    )
    stats = annotate.annotate_file(src, dst)
    assert stats == {"poems": 2, "stanzas": 1, "duplicates": 1, "verified": 0}
    record = json.loads(dst.read_text(encoding="utf-8"))
    assert record["n_lines"] == 4
    assert record["rhyme_scheme"] == "ABAB"
    assert len(record["syllables"]) == 4 and record["syll_mean"] > 4
    assert record["poem_id"] == "a" and record["stanza_idx"] == 0


# ---------------------------------------------------------------- fetcher


def fake_wiki(request: httpx.Request) -> httpx.Response:
    p = dict(request.url.params)
    assert p["maxlag"] == "5" and request.headers["User-Agent"].startswith("LMusic")
    if p.get("prop") == "links":
        links = {
            "Autor:Mihai Eminescu": [],  # fetcher must fall back
            "Author:Mihai Eminescu": ["Luceafărul", "Poezii (Eminescu)"],
            "Poezii (Eminescu)": ["Somnoroase păsărele", "Luceafărul"],
        }[p["titles"]]
        pages = [{"title": p["titles"], "links": [{"title": t} for t in links]}]
        return httpx.Response(200, json={"query": {"pages": pages}})
    contents = {
        "Luceafărul": PAGE,
        "Poezii (Eminescu)": "Listă: [[Somnoroase păsărele]]",
        "Somnoroase păsărele": "<poem>Somnoroase păsărele\nPe la cuiburi se adună,"
        "\nSe ascund în rămurele -\nNoapte bună!</poem>",
    }
    pages = [
        {"title": t, "revisions": [{"slots": {"main": {"content": contents[t]}}}]}
        for t in p["titles"].split("|")
    ]
    return httpx.Response(200, json={"query": {"pages": pages}})


def test_fetch_author_follows_collections():
    client = httpx.Client(
        transport=httpx.MockTransport(fake_wiki),
        headers={"User-Agent": "LMusic/test (x@y.ro)"},
    )
    wiki = fw.WikiClient("LMusic/test", pause=0, client=client)
    poems = fw.fetch_author(wiki, "Mihai Eminescu", max_pages=10)
    titles = sorted(p["title"] for p in poems)
    assert titles == ["Luceafărul", "Somnoroase păsărele"]
    som = next(p for p in poems if p["title"] == "Somnoroase păsărele")
    assert som["poem_id"] == "mihai-eminescu/somnoroase-pasarele"
    assert som["source_url"].endswith("Somnoroase_p%C4%83s%C4%83rele")
    assert len(som["stanzas"]) == 1 and len(som["stanzas"][0]) == 4


def test_fetcher_requires_real_user_agent(monkeypatch, tmp_path):
    monkeypatch.setenv("WIKI_USER_AGENT", "LMusic/0.1 (your-email@example.com)")
    monkeypatch.chdir(tmp_path)  # no .env here
    with pytest.raises(SystemExit):
        fw.main([])


def test_only_public_domain_authors():
    assert all(year <= 1955 for year in fw.AUTHORS.values())


# ---------------------------------------------------------------- indexer


def test_index_corpus_into_memory_store(tmp_path, monkeypatch):
    monkeypatch.setenv("LMUSIC_ROLEX_PATH", str(tmp_path / "missing.txt"))
    src, dst = tmp_path / "poems.jsonl", tmp_path / "stanzas.jsonl"
    write_jsonl(
        src,
        [
            poem("codru", [STANZA]),
            poem(
                "mare",
                [
                    [
                        "Marea albastră cântă",
                        "Valuri lin se sparg",
                        "Dorul meu de mare",
                        "Plânge pe catarg",
                    ]
                ],
            ),
        ],
    )
    annotate.annotate_file(src, dst)
    stanzas = read_corpus(dst)
    bm25 = BM25Encoder.fit([s.text for s in stanzas])
    emb = FakeEmbedder(dim=32)
    store = StanzaStore(QdrantClient(":memory:"), "t", dim=32)
    store.create()
    assert index_stanzas(stanzas, store, emb, bm25, batch_size=1) == 2
    assert index_stanzas(stanzas, store, emb, bm25) == 2  # re-run overwrites
    assert store.count() == 2
    hits = store.search(
        emb.embed_query("valuri de mare"), bm25.encode_query("valuri de mare"), limit=1
    )
    assert hits[0].stanza.poem_id == "mare"


# ---------------------------------------------------------------- chunks


def test_poem_units_windows_and_stanzas():
    p = poem("p", [STANZA, STANZA[:2], ["un singur vers"]])
    assert annotate.poem_units(p, None) == [STANZA, STANZA[:2]]
    lines = STANZA + STANZA[:2] + ["un singur vers"]  # 7 lines
    assert annotate.poem_units(p, 2) == [lines[0:2], lines[2:4], lines[4:6]]
    assert annotate.poem_units(p, 4) == [lines[0:4]]
    assert annotate.poem_units(p, 8) == []


def test_duplicate_poem_ids_get_suffix(tmp_path):
    src = tmp_path / "poems.jsonl"
    write_jsonl(src, [poem("x", [STANZA]), poem("x", [STANZA[:2]])])
    assert [p["poem_id"] for p in annotate.read_poems(src)] == ["x", "x-2"]


def test_chunk_layout_paths():
    from src.rag.config import Settings, chunk_layout

    s = Settings()
    assert chunk_layout(s).collection == "stanzas"
    layout = chunk_layout(s, 4)
    assert layout.collection == "stanzas_chunks_4"
    assert layout.corpus_path.name == "chunks_4.jsonl"
    assert layout.qdrant_path.name == "stanzas_chunks_4"
    assert chunk_layout(s).qdrant_path.name == "stanzas"
    with pytest.raises(ValueError):
        chunk_layout(s, 3)
