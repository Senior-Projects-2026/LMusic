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

    from src.rag.retriever import retrieve_context, format_examples
    examples = retrieve_context("dragoste pierdută", strategy="hyde",
                                n_lines=4, rhyme_scheme="ABAB", syllables=8)
    prompt_part = format_examples(examples)     # list of dicts -> text

retrieve_with_trace() takes the same arguments and also returns the trace
(filter level, LLM calls, timings) for the evaluation.

Command line:

    python -m src.rag.retriever "dor de casă" --strategy evaluator --lines 4
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import time
from typing import Any

from src.rag.config import Settings, chunk_layout, get_settings
from src.rag.embeddings import Embedder, LMStudioEmbedder, average
from src.rag.llm import LLM, LLMError, LMStudioLLM, chat_json
from src.rag.schema import Hit, RetrievalResult
from src.rag.sparse import BM25Encoder
from src.rag.store import StanzaStore, open_local

STRATEGIES = ("standard", "hyde", "evaluator")
STRATEGY_ALIASES = {"llm_evaluator": "evaluator", "llm-evaluator": "evaluator"}

# Form words in a request ("4 versuri, rimă ABAB, 8 silabe") say nothing about
# the theme and only add noise to the search; the form goes in the filters.
_FORM_NOISE = [
    re.compile(
        r"\b\d+\s*(?:de\s+)?(?:versuri|vers|silabe|silabă|strofe|strofă)"
        r"(?:\s+pe\s+vers)?\b",
        re.I,
    ),
    re.compile(
        r"\b(?:cu\s+)?rim[ăa]\s+(?:încrucișată|încrucisata|împerecheată|"
        r"imperecheata|îmbrățișată|imbratisata|monorimă|[A-H]{2,8})\b",
        re.I,
    ),
    re.compile(r"\b(?:schem[ăa]\s+(?:de\s+)?rim[ăa]\s*)?[A-H]{4,8}\b"),
]


def clean_query(query: str) -> str:
    """Remove form words so only the theme is searched."""
    text = query
    for pattern in _FORM_NOISE:
        text = pattern.sub(" \u00a6 ", text)
    # drop connectors left next to a removed part ("... și ¦ despre ...")
    text = re.sub(
        r"(?:\b(?:și|cu|de|în)\s+)?\u00a6(?:\s+(?:și|cu|de|în)\b)?", " ", text
    )
    text = re.sub(r"\s*([,;:])(\s*[,;:])+", r"\1", text)
    text = re.sub(r"\s+([,;:.?!])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip(" ,;:.-")
    return text if len(text) >= 3 else query.strip()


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


class _Timer:
    """Adds elapsed milliseconds to trace["timings_ms"][name]."""

    def __init__(self, trace: dict, name: str):
        self.trace, self.name = trace, name

    def __enter__(self):
        self.start = time.perf_counter()

    def __exit__(self, *exc):
        timings = self.trace.setdefault("timings_ms", {})
        elapsed = round((time.perf_counter() - self.start) * 1000)
        timings[self.name] = timings.get(self.name, 0) + elapsed


class Retriever:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        llm: LLM,
        client=None,
        fusion: str = "rrf",
        hold_open: bool = True,
        lock_wait_s: float = 15.0,
    ):
        """`client`: one Qdrant client for every chunking (tests). Without
        it, each chunking's own folder is opened the first time it is used.

        hold_open=False closes the folders after every retrieve(), so other
        processes (MCP server, cache script, indexer) can use the same index;
        a folder that is busy is retried for up to `lock_wait_s` seconds.
        """
        self.settings = settings
        self.embedder = embedder
        self.llm = llm
        self.client = client
        self.fusion = fusion
        self.hold_open = hold_open
        self.lock_wait_s = lock_wait_s
        self._clients: dict[int | None, Any] = {}
        self._indexes: dict[int | None, tuple[StanzaStore, BM25Encoder]] = {}

    @classmethod
    def from_settings(
        cls, settings: Settings | None = None, hold_open: bool | None = None
    ) -> "Retriever":
        """hold_open defaults to the LMUSIC_QDRANT_HOLD env var ("1")."""
        settings = settings or get_settings()
        if hold_open is None:
            hold_open = os.environ.get("LMUSIC_QDRANT_HOLD", "1").strip() != "0"
        return cls(
            settings,
            LMStudioEmbedder(settings),
            LMStudioLLM(settings),
            hold_open=hold_open,
        )

    def close(self) -> None:
        for client in self._clients.values():
            client.close()
        self._clients.clear()
        self._indexes.clear()

    def _client_for(self, chunk_size: int | None, layout):
        if self.client is not None:
            return self.client
        if chunk_size not in self._clients:
            if not layout.qdrant_path.exists():
                raise RuntimeError(
                    f"index folder {layout.qdrant_path} not found; run "
                    f"python -m src.rag.indexer --chunks {chunk_size or 'stanza'}"
                )
            wait = 0.0 if self.hold_open else self.lock_wait_s
            self._clients[chunk_size] = open_local(layout.qdrant_path, wait)
        return self._clients[chunk_size]

    def index(self, chunk_size: int | None) -> tuple[StanzaStore, BM25Encoder]:
        if chunk_size not in self._indexes:
            layout = chunk_layout(self.settings, chunk_size)
            client = self._client_for(chunk_size, layout)
            if not client.collection_exists(layout.collection):
                raise RuntimeError(
                    f"collection '{layout.collection}' not found; run "
                    f"python -m src.rag.indexer --chunks "
                    f"{chunk_size or 'stanza'}"
                )
            store = StanzaStore(client, layout.collection, self.settings.embed_dim)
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
        strategy = STRATEGY_ALIASES.get(strategy, strategy)
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if not query.strip():
            raise ValueError("query is empty")
        original, query = query, clean_query(query)
        form = dict(n_lines=n_lines, rhyme_scheme=rhyme_scheme, syllables=syllables)
        trace: dict[str, Any] = {
            "request": original,
            "query": query,
            "chunk_size": chunk_size or "stanza",
            "form": {k: v for k, v in form.items() if v is not None},
            "llm_calls": 0,
        }
        started = time.perf_counter()
        method = getattr(self, f"_{strategy}")
        try:
            hits = method(query, chunk_size, top_k, form, trace)
        finally:
            if not self.hold_open:
                self.close()  # release the folder for other processes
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
            with _Timer(trace, "embed"):
                dense = self.embedder.embed_query(query)
        sparse = bm25.encode_query(sparse_text or query)
        with _Timer(trace, "search"):
            hits, level = store.search_relaxed(
                dense,
                sparse,
                limit=limit,
                min_hits=min_hits,
                fusion=self.fusion,
                **form,
            )
        trace["filter_level"] = level
        return hits

    def _standard(self, query, chunk_size, top_k, form, trace) -> list[Hit]:
        return self._search(query, chunk_size, top_k, top_k, form, trace)

    def _hyde(self, query, chunk_size, top_k, form, trace) -> list[Hit]:
        trace["llm_calls"] += 1
        try:
            with _Timer(trace, "llm"):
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
        with _Timer(trace, "embed"):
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
        with _Timer(trace, "llm"):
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
                with _Timer(trace, "llm"):
                    rewritten = chat_json(
                        self.llm,
                        rewrite_messages(query),
                        REWRITE_SCHEMA,
                        max_tokens=80,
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


def _close_default() -> None:
    global _default
    if _default is not None:
        _default.close()
        _default = None


def _default_retriever() -> Retriever:
    global _default
    if _default is None:
        _default = Retriever.from_settings()
        atexit.register(_close_default)  # close Qdrant before Python shuts down
    return _default


def retrieve_with_trace(
    query: str,
    strategy: str = "standard",
    chunk_size: int | None = None,
    top_k: int = 3,
    n_lines: int | None = None,
    rhyme_scheme: str | None = None,
    syllables: int | None = None,
) -> RetrievalResult:
    """Like retrieve_context, but returns hits and the trace (for Experiment 2)."""
    return _default_retriever().retrieve(
        query, strategy, chunk_size, top_k, n_lines, rhyme_scheme, syllables
    )


def retrieve_context(
    query: str,
    strategy: str = "standard",
    chunk_size: int | None = None,
    top_k: int = 3,
    n_lines: int | None = None,
    rhyme_scheme: str | None = None,
    syllables: int | None = None,
) -> list[dict[str, Any]]:
    """Team contract: example stanzas for one generation request.

    Returns a list of dicts with "text", "author", "title", "source_url",
    "n_lines", "rhyme_scheme", "syllables" and "score" (what the ReAct agent
    puts in its prompt). strategy: "standard", "hyde", "evaluator" (alias
    "llm_evaluator"). chunk_size None = natural stanzas; 2, 4 or 8 = windows of
    that many lines. The query may be the whole user prompt: form words are
    removed before searching.
    """
    result = retrieve_with_trace(
        query, strategy, chunk_size, top_k, n_lines, rhyme_scheme, syllables
    )
    return result.to_dict()["examples"]


def format_examples(result: RetrievalResult | list[dict[str, Any]]) -> str:
    """Examples as a block of text for the generator prompt."""
    examples = (
        result.to_dict()["examples"] if isinstance(result, RetrievalResult) else result
    )
    if not examples:
        return "Nu am găsit exemple relevante."
    return "\n\n".join(
        f"Exemplul {i} ({ex['author']}, «{ex['title']}»):\n{ex['text']}"
        for i, ex in enumerate(examples, 1)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Try the retriever.")
    parser.add_argument("query")
    parser.add_argument(
        "--strategy", choices=[*STRATEGIES, *STRATEGY_ALIASES], default="standard"
    )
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
