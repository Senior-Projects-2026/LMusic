"""Retrieve example stanzas for the generator with one of three strategies.

    standard   the request is the query; hybrid search (dense + BM25) with
               form filters that loosen until enough poems match. 0 LLM calls.
    hyde       the LLM writes 1-3 hypothetical stanzas; their vectors are
               averaged with the query vector, and their words added to the
               BM25 query. 1 LLM call; falls back to standard on failure.
    evaluator  standard search for N=10 candidates, then one LLM call grades
               them 0-2; if fewer than 2 are useful, the LLM rewrites the
               query once and the search is repeated. 1-3 LLM calls.

Public entry point for the agent and the MCP server:

    from src.rag.retriever import retrieve_context
    result = retrieve_context("dragoste pierdută", strategy="hyde",
                              n_lines=4, rhyme_scheme="ABAB", syllables=8)
    prompt_part = format_examples(result)

Command line:

    python -m src.rag.retriever "dor de casă" --strategy evaluator --lines 4
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from src.rag.config import Settings, chunk_layout, get_settings
from src.rag.embeddings import Embedder, LMStudioEmbedder, average
from src.rag.llm import LLM, LLMError, LMStudioLLM, chat_json
from src.rag.schema import Hit, RetrievalResult
from src.rag.sparse import BM25Encoder
from src.rag.store import StanzaStore, open_local

STRATEGIES = ("standard", "hyde", "evaluator")
EVALUATOR_CANDIDATES = 10
MIN_USEFUL = 2

HYDE_SCHEMA = {
    "type": "object",
    "properties": {
        "stanzas": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 3,
        }
    },
    "required": ["stanzas"],
    "additionalProperties": False,
}

GRADES_SCHEMA = {
    "type": "object",
    "properties": {
        "grades": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "score": {"type": "integer", "enum": [0, 1, 2]},
                },
                "required": ["id", "score"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["grades"],
    "additionalProperties": False,
}

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
    "additionalProperties": False,
}


def form_hint(n_lines: int | None, rhyme_scheme: str | None, syllables: int | None):
    parts = []
    if n_lines:
        parts.append(f"{n_lines} versuri")
    if rhyme_scheme:
        parts.append(f"rimă {rhyme_scheme}")
    if syllables:
        parts.append(f"aproximativ {syllables} silabe pe vers")
    return ", ".join(parts)


def hyde_messages(query: str, hint: str) -> list[dict[str, str]]:
    form = f" Formă: {hint}." if hint else ""
    return [
        {
            "role": "system",
            "content": "Ești un poet român. Scrii versuri în limba română, "
            "fără explicații.",
        },
        {
            "role": "user",
            "content": f"Scrie 2 strofe scurte, diferite, pe această temă: "
            f"«{query}».{form} Răspunde în JSON: "
            '{"stanzas": ["strofa 1", "strofa 2"]}, versurile separate prin \\n.',
        },
    ]


def grade_messages(query: str, hits: list[Hit]) -> list[dict[str, str]]:
    listing = "\n\n".join(f"[{i}] {hit.stanza.text}" for i, hit in enumerate(hits))
    return [
        {
            "role": "system",
            "content": "Evaluezi dacă strofe românești sunt exemple utile pentru "
            "a scrie versuri noi pe o temă dată. Ești strict și obiectiv.",
        },
        {
            "role": "user",
            "content": f"Cererea: «{query}»\n\nStrofe candidate:\n\n{listing}\n\n"
            "Pentru fiecare strofă dă un scor: 2 = aceeași temă sau stare, "
            "exemplu bun; 1 = legătură parțială; 0 = fără legătură. "
            'Răspunde în JSON: {"grades": [{"id": 0, "score": 2}, ...]} '
            "cu câte o notă pentru fiecare id.",
        },
    ]


def rewrite_messages(query: str) -> list[dict[str, str]]:
    return [
        {
            "role": "user",
            "content": f"Cererea unui utilizator pentru versuri: «{query}».\n"
            "Rescrie-o ca 5-8 cuvinte-cheie românești (teme, imagini, stări) "
            "potrivite pentru a căuta poezii clasice românești. "
            'Răspunde în JSON: {"query": "cuvinte cheie"}.',
        }
    ]


class Retriever:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        llm: LLM,
        client,
        fusion: str = "rrf",
    ):
        self.settings = settings
        self.embedder = embedder
        self.llm = llm
        self.client = client
        self.fusion = fusion
        self._indexes: dict[int | None, tuple[StanzaStore, BM25Encoder]] = {}

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "Retriever":
        settings = settings or get_settings()
        return cls(
            settings,
            LMStudioEmbedder(settings),
            LMStudioLLM(settings),
            open_local(settings.qdrant_path),
        )

    def close(self) -> None:
        self.client.close()

    def index(self, chunk_size: int | None) -> tuple[StanzaStore, BM25Encoder]:
        if chunk_size not in self._indexes:
            layout = chunk_layout(self.settings, chunk_size)
            if not self.client.collection_exists(layout.collection):
                raise RuntimeError(
                    f"collection '{layout.collection}' not found; run "
                    f"python -m src.rag.indexer --chunks "
                    f"{chunk_size or 'stanza'}"
                )
            store = StanzaStore(self.client, layout.collection, self.settings.embed_dim)
            bm25 = BM25Encoder.load(layout.bm25_params_path)
            self._indexes[chunk_size] = (store, bm25)
        return self._indexes[chunk_size]

    # ------------------------------------------------------------ public

    def retrieve(
        self,
        query: str,
        strategy: str = "standard",
        chunk_size: int | None = None,
        top_k: int = 3,
        n_lines: int | None = None,
        rhyme_scheme: str | None = None,
        syllables: int | None = None,
    ) -> RetrievalResult:
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if not query.strip():
            raise ValueError("query is empty")
        form = dict(n_lines=n_lines, rhyme_scheme=rhyme_scheme, syllables=syllables)
        trace: dict[str, Any] = {
            "query": query,
            "chunk_size": chunk_size or "stanza",
            "form": {k: v for k, v in form.items() if v is not None},
            "llm_calls": 0,
        }
        started = time.perf_counter()
        method = getattr(self, f"_{strategy}")
        hits = method(query, chunk_size, top_k, form, trace)
        trace["latency_ms"] = round((time.perf_counter() - started) * 1000)
        return RetrievalResult(strategy, hits, trace)

    # ------------------------------------------------------------ strategies

    def _search(
        self,
        query,
        chunk_size,
        limit,
        min_hits,
        form,
        trace,
        dense=None,
        sparse_text=None,
    ):
        store, bm25 = self.index(chunk_size)
        if dense is None:
            dense = self.embedder.embed_query(query)
        sparse = bm25.encode_query(sparse_text or query)
        hits, level = store.search_relaxed(
            dense, sparse, limit=limit, min_hits=min_hits, fusion=self.fusion, **form
        )
        trace["filter_level"] = level
        return hits

    def _standard(self, query, chunk_size, top_k, form, trace) -> list[Hit]:
        return self._search(query, chunk_size, top_k, top_k, form, trace)

    def _hyde(self, query, chunk_size, top_k, form, trace) -> list[Hit]:
        trace["llm_calls"] += 1
        try:
            answer = chat_json(
                self.llm,
                hyde_messages(query, form_hint(**form)),
                HYDE_SCHEMA,
                temperature=0.7,
                max_tokens=400,
            )
            hypotheses = [s.strip() for s in answer["stanzas"] if s.strip()][:3]
            if not hypotheses:
                raise LLMError("no hypothetical stanzas")
        except (LLMError, KeyError, TypeError) as exc:
            trace["fallback"] = f"standard ({exc})"
            return self._standard(query, chunk_size, top_k, form, trace)
        trace["hypotheses"] = hypotheses
        vectors = [self.embedder.embed_query(query)]
        vectors += self.embedder.embed_documents(hypotheses)
        return self._search(
            query,
            chunk_size,
            top_k,
            top_k,
            form,
            trace,
            dense=average(vectors),
            sparse_text=" ".join([query, *hypotheses]),
        )

    def _grade(self, query: str, hits: list[Hit], trace) -> list[tuple[Hit, int]]:
        trace["llm_calls"] += 1
        answer = chat_json(
            self.llm, grade_messages(query, hits), GRADES_SCHEMA, max_tokens=300
        )
        scores = {
            g["id"]: g["score"]
            for g in answer.get("grades", [])
            if isinstance(g.get("id"), int) and g.get("score") in (0, 1, 2)
        }
        return [(hit, scores.get(i, 0)) for i, hit in enumerate(hits)]

    def _evaluator(self, query, chunk_size, top_k, form, trace) -> list[Hit]:
        rounds = []
        current = query
        for attempt in range(2):
            candidates = self._search(
                current, chunk_size, EVALUATOR_CANDIDATES, top_k, form, trace
            )
            if not candidates:
                useful = []
                break
            try:
                graded = self._grade(query, candidates, trace)
            except LLMError as exc:
                trace["fallback"] = f"standard ({exc})"
                return candidates[:top_k]
            rounds.append({"query": current, "scores": [s for _, s in graded]})
            useful = [(h, s) for h, s in graded if s >= 1]
            if len(useful) >= MIN_USEFUL or attempt == 1:
                break
            trace["llm_calls"] += 1
            try:
                rewritten = chat_json(
                    self.llm, rewrite_messages(query), REWRITE_SCHEMA, max_tokens=80
                )["query"].strip()
            except (LLMError, KeyError, TypeError, AttributeError):
                break
            if not rewritten:
                break
            current = rewritten
        trace["rounds"] = rounds
        # Stable sort: higher score first, search order within a score.
        useful.sort(key=lambda pair: -pair[1])
        if not useful:
            trace["no_relevant_examples"] = True
        return [hit for hit, _ in useful[:top_k]]


# ---------------------------------------------------------------- helpers

_default: Retriever | None = None


def retrieve_context(
    query: str,
    strategy: str = "standard",
    chunk_size: int | None = None,
    top_k: int = 3,
    n_lines: int | None = None,
    rhyme_scheme: str | None = None,
    syllables: int | None = None,
) -> RetrievalResult:
    """Team contract: example stanzas for one generation request.

    chunk_size None = natural stanzas; 2, 4 or 8 = windows of that many lines.
    The index is opened once per process (Qdrant local mode allows only one
    process: the MCP server or this one).
    """
    global _default
    if _default is None:
        _default = Retriever.from_settings()
    return _default.retrieve(
        query, strategy, chunk_size, top_k, n_lines, rhyme_scheme, syllables
    )


def format_examples(result: RetrievalResult) -> str:
    """Examples as a block of text for the generator prompt."""
    if not result.hits:
        return "Nu am găsit exemple relevante."
    blocks = []
    for i, hit in enumerate(result.hits, 1):
        s = hit.stanza
        blocks.append(f"Exemplul {i} ({s.author}, «{s.title}»):\n{s.text}")
    return "\n\n".join(blocks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Try the retriever.")
    parser.add_argument("query")
    parser.add_argument("--strategy", choices=STRATEGIES, default="standard")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--lines", type=int, default=None)
    parser.add_argument("--rhyme", default=None)
    parser.add_argument("--syllables", type=int, default=None)
    args = parser.parse_args(argv)
    retriever = Retriever.from_settings()
    try:
        result = retriever.retrieve(
            args.query,
            args.strategy,
            args.chunk_size,
            args.top_k,
            args.lines,
            args.rhyme,
            args.syllables,
        )
    finally:
        retriever.close()
    print(format_examples(result))
    print("\ntrace:", json.dumps(result.trace, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
