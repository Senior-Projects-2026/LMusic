"""Offline tests for the RAG building blocks (no LM Studio, no disk index)."""

import json
import math
import zlib
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient

from src.rag.config import Settings, get_settings
from src.rag.embeddings import (
    EmbeddingError,
    FakeEmbedder,
    LMStudioEmbedder,
    average,
    l2_normalize,
    query_text,
)
from src.rag.llm import FakeLLM, LLMError, LMStudioLLM, chat_json, clean_output
from src.rag.schema import RetrievalResult, Stanza, point_id
from src.rag.sparse import BM25Encoder, analyze, normalize, term_id
from src.rag.store import (
    StanzaStore,
    StoreError,
    form_filter,
    open_local,
    relaxation_ladder,
)

# ---------------------------------------------------------------- config


def test_settings_defaults(monkeypatch):
    for name in ("LMUSIC_EMBED_KIND", "LMUSIC_EMBED_DIM", "LMUSIC_CHAT_MODEL"):
        monkeypatch.delenv(name, raising=False)
    s = get_settings()
    assert s.llm_base_url == "http://localhost:1234/v1"
    assert s.embed_dim == 1024 and s.embed_kind == "bge-m3"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("LMUSIC_EMBED_KIND", "qwen3")
    monkeypatch.setenv("LMUSIC_EMBED_DIM", "1024")
    monkeypatch.setenv("LMUSIC_CHAT_MODEL", "qwen3-4b")
    s = get_settings()
    assert (s.embed_kind, s.chat_model) == ("qwen3", "qwen3-4b")


def test_settings_reject_unknown_embedder():
    with pytest.raises(ValueError):
        Settings(embed_kind="word2vec")


# ---------------------------------------------------------------- sparse


def test_normalize_fixes_cedilla_diacritics():
    assert normalize("Ţară şi ŞTIUŢĂ") == "țară și știuță"


def test_analyze_drops_stopwords_and_stems():
    terms = analyze("Și dorul meu de iubire")
    assert "și" not in terms and "de" not in terms
    assert "dor" in terms and "iubir" in terms


def test_cedilla_and_comma_forms_give_same_terms():
    assert analyze("ţară şes") == analyze("țară șes")


def test_term_id_is_stable():
    assert term_id("dor") == zlib.crc32("dor".encode())


def test_query_vector_has_unit_weights():
    vec = BM25Encoder().encode_query("dor de mare, dor de mare")
    assert len(vec.indices) == len(set(vec.indices)) == 2
    assert vec.values == [1.0, 1.0]


def test_document_weights_saturate_and_normalize_length():
    enc = BM25Encoder(avg_len=4)
    once = enc.encode_document("mare luna codru izvor")
    many = enc.encode_document("mare mare mare mare")
    w_once = dict(zip(once.indices, once.values))[term_id("mar")]
    w_many = many.values[0]
    assert w_many > w_once  # more occurrences score higher...
    assert w_many < 4 * w_once  # ...but not linearly (saturation)
    assert w_many < enc.k1 + 1


def test_bm25_fit_save_load(tmp_path):
    enc = BM25Encoder.fit(["mare albastră", "codru verde și des"])
    assert enc.avg_len == pytest.approx(2.5)
    path = tmp_path / "bm25.json"
    enc.save(path)
    assert BM25Encoder.load(path) == enc
    assert json.loads(path.read_text())["k1"] == 1.2


# ---------------------------------------------------------------- schema


def make_stanza(poem: str, idx: int, text: str, **kw) -> Stanza:
    lines = text.split("\n")
    base = dict(
        text=text,
        author=kw.pop("author", "Mihai Eminescu"),
        title=kw.pop("title", poem),
        poem_id=poem,
        stanza_idx=idx,
        n_lines=len(lines),
        syllables=[8] * len(lines),
        syll_mean=8.0,
        rhyme_scheme="ABAB",
        source_url=f"https://ro.wikisource.org/wiki/{poem}",
    )
    base.update(kw)
    return Stanza(**base)


def test_point_id_is_deterministic():
    assert point_id("eminescu/luceafarul", 3) == point_id("eminescu/luceafarul", 3)
    assert point_id("eminescu/luceafarul", 3) != point_id("eminescu/luceafarul", 4)


def test_stanza_payload_round_trip():
    s = make_stanza("p1", 0, "a\nb\nc\nd")
    assert Stanza.from_payload({**s.to_payload(), "extra": 1}) == s


def test_retrieval_result_to_dict():
    from src.rag.schema import Hit

    s = make_stanza("p1", 0, "a\nb\nc\nd")
    out = RetrievalResult("standard", [Hit(s, 0.5)], {"llm_calls": 0}).to_dict()
    assert out["found"] and out["examples"][0]["author"] == "Mihai Eminescu"


# ---------------------------------------------------------------- embeddings


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_fake_embedder_is_normalized_and_deterministic():
    emb = FakeEmbedder(dim=32)
    v1, v2 = emb.embed_documents(["dor de mare", "dor de mare"])
    assert v1 == v2 and math.isclose(cosine(v1, v1), 1.0)


def test_fake_embedder_shared_words_are_closer():
    emb = FakeEmbedder(dim=128)
    q = emb.embed_query("dorul de mare albastră")
    near = emb.embed_documents(["marea albastră și dorul"])[0]
    far = emb.embed_documents(["codrul verde de brazi"])[0]
    assert cosine(q, near) > cosine(q, far)


def test_l2_normalize_rejects_bad_vectors():
    with pytest.raises(EmbeddingError):
        l2_normalize([0.0, 0.0])
    with pytest.raises(EmbeddingError):
        l2_normalize([1.0, float("nan")])


def test_average_is_normalized():
    v = average([[1.0, 0.0], [0.0, 1.0]])
    assert math.isclose(v[0], v[1]) and math.isclose(cosine(v, v), 1.0)


def test_query_prefix_by_model_kind():
    assert query_text("dor", "bge-m3") == "dor"
    assert query_text("dor", "qwen3").startswith("Instruct: ")
    assert query_text("dor", "qwen3").endswith("\nQuery: dor")


class FakeOpenAI:
    """Mimics the parts of the openai client the wrappers use."""

    def __init__(self, dim=4, content="ok"):
        self.dim, self.content = dim, content
        self.embed_inputs, self.chat_kwargs = [], []
        self.embeddings = SimpleNamespace(create=self._embed)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))

    def _embed(self, model, input):
        self.embed_inputs.append(input)
        data = [
            SimpleNamespace(index=i, embedding=[1.0] + [0.0] * (self.dim - 1))
            for i in range(len(input))
        ]
        return SimpleNamespace(data=list(reversed(data)))

    def _chat(self, **kwargs):
        self.chat_kwargs.append(kwargs)
        msg = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_lmstudio_embedder_batches_and_prefixes():
    client = FakeOpenAI(dim=4)
    settings = Settings(embed_dim=4, embed_kind="qwen3")
    emb = LMStudioEmbedder(settings, batch_size=2, client=client)
    assert len(emb.embed_documents(["a", "b", "c"])) == 3
    assert [len(b) for b in client.embed_inputs] == [2, 1]
    emb.embed_query("dor")
    assert client.embed_inputs[-1][0].startswith("Instruct: ")


def test_lmstudio_embedder_checks_dimension():
    emb = LMStudioEmbedder(Settings(embed_dim=8), client=FakeOpenAI(dim=4))
    with pytest.raises(EmbeddingError, match="LMUSIC_EMBED_DIM"):
        emb.embed_documents(["a"])


# ---------------------------------------------------------------- llm


def test_clean_output_strips_think_blocks():
    assert clean_output("<think>hmm</think>\n Salut") == "Salut"
    assert clean_output("<think>never closed") == ""


def test_lmstudio_llm_sends_json_schema():
    client = FakeOpenAI(content='<think>x</think>{"relevant": true, "reason": "r"}')
    llm = LMStudioLLM(Settings(), client=client)
    schema = {"type": "object", "properties": {"relevant": {"type": "boolean"}}}
    out = chat_json(llm, [{"role": "user", "content": "?"}], schema)
    assert out["relevant"] is True
    sent = client.chat_kwargs[0]
    assert sent["response_format"]["json_schema"]["schema"] == schema
    assert sent["model"] == "lmusic-chat"


def test_lmstudio_llm_empty_answer_raises():
    llm = LMStudioLLM(Settings(), client=FakeOpenAI(content=""))
    with pytest.raises(LLMError):
        llm.chat([{"role": "user", "content": "?"}])


def test_chat_json_accepts_fenced_json_and_rejects_prose():
    llm = FakeLLM(lambda m, s: '```json\n{"a": 1}\n```')
    assert chat_json(llm, [], {})["a"] == 1
    with pytest.raises(LLMError):
        chat_json(FakeLLM(lambda m, s: "nu știu"), [], {})


# ---------------------------------------------------------------- store


def lines(*rows):
    return "\n".join(rows)


CORPUS = [
    (
        "mare",
        0,
        lines(
            "Marea albastră cântă",
            "Valuri lin se sparg",
            "Dorul meu de mare",
            "Plânge pe catarg",
        ),
    ),
    (
        "mare",
        1,
        lines("Valuri de mare", "Peste nisip", "Dor de mare", "Sub cer de chip"),
    ),
    (
        "codru",
        0,
        lines(
            "Codrul verde mă cheamă",
            "Frunza cade lin",
            "Izvorul mă îndeamnă",
            "La un drum senin",
        ),
    ),
    (
        "iarna",
        0,
        lines(
            "Ninge peste sat",
            "Fulgii albi coboară",
            "Gerul a-nghețat",
            "Râul de la moară",
        ),
    ),
    (
        "iubire",
        0,
        lines(
            "Iubirea mea e dor",
            "Și lacrimi în privire",
            "Mă stinge ca un nor",
            "Această amintire",
            "Și totuși o iubesc",
            "Cu dor nemărginit",
        ),
    ),
]


@pytest.fixture()
def store():
    emb = FakeEmbedder(dim=64)
    stanzas = []
    for poem, idx, text in CORPUS:
        n = len(text.split("\n"))
        scheme = "ABABCC" if n == 6 else "ABAB"
        syll = 7.0 if poem != "iarna" else 5.5
        stanzas.append(
            make_stanza(poem, idx, text, rhyme_scheme=scheme, syll_mean=syll)
        )
    bm25 = BM25Encoder.fit([s.text for s in stanzas])
    st = StanzaStore(QdrantClient(":memory:"), "test", dim=64)
    st.create()
    st.upsert(
        stanzas,
        emb.embed_documents([s.text for s in stanzas]),
        [bm25.encode_document(s.text) for s in stanzas],
    )
    st.emb, st.bm25 = emb, bm25
    return st


def query(store, text):
    return store.emb.embed_query(text), store.bm25.encode_query(text)


def test_upsert_is_idempotent(store):
    assert store.count() == 5
    store.create()  # does not wipe an existing collection
    assert store.count() == 5


def test_hybrid_search_ranks_topic_first(store):
    hits = store.search(*query(store, "un cântec despre dorul de mare"), limit=3)
    assert hits[0].stanza.poem_id == "mare"


def test_sparse_only_and_dense_only_work(store):
    dense, sparse = query(store, "ninge fulgi")
    assert store.search(None, sparse, limit=1)[0].stanza.poem_id == "iarna"
    assert store.search(dense, None, limit=5)


def test_filters_restrict_form(store):
    dense, sparse = query(store, "dor")
    hits = store.search(dense, sparse, form_filter(n_lines=6), limit=10)
    assert {h.stanza.poem_id for h in hits} == {"iubire"}
    hits = store.search(dense, sparse, form_filter(syllables=5), limit=10)
    assert {h.stanza.poem_id for h in hits} == {"iarna"}


def test_relaxation_ladder_skips_duplicate_levels():
    names = [n for n, _ in relaxation_ladder(4, None, None)]
    assert names == ["lines", "none"]
    assert [n for n, _ in relaxation_ladder(None, None, None)] == ["none"]
    assert [n for n, _ in relaxation_ladder(4, "ABAB", 8)] == [
        "lines+rhyme+syllables",
        "lines+rhyme",
        "rhyme",
        "none",
    ]


def test_search_relaxed_keeps_one_stanza_per_poem(store):
    dense, sparse = query(store, "dorul de mare")
    hits, level = store.search_relaxed(dense, sparse, n_lines=4, limit=3)
    poems = [h.stanza.poem_id for h in hits]
    assert len(poems) == len(set(poems)) == 3
    assert level == "lines"


def test_search_relaxed_loosens_when_too_few(store):
    dense, sparse = query(store, "iubire")
    hits, level = store.search_relaxed(
        dense, sparse, n_lines=6, rhyme_scheme="ABABCC", syllables=7, limit=3
    )
    assert level != "lines+rhyme+syllables"
    assert len(hits) == 3


def test_open_local_reports_lock(tmp_path):
    first = open_local(tmp_path / "q")
    try:
        with pytest.raises(StoreError, match="MCP server"):
            open_local(tmp_path / "q")
    finally:
        first.close()


# ---------------------------------------------------------------- live


@pytest.mark.integration
def test_lmstudio_embeddings_live():
    settings = get_settings()
    emb = LMStudioEmbedder(settings)
    q = emb.embed_query("un cântec trist despre dorul de casă")
    near, far = emb.embed_documents(
        ["Mi-e dor de casa mea și de părinți", "Prețul acțiunilor a crescut azi"]
    )
    assert len(q) == settings.embed_dim
    assert cosine(q, near) > cosine(q, far)
