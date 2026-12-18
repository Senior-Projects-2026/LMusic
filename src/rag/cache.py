"""Frozen RAG contexts for Experiment 3.

The example stanzas for the 50 golden prompts are retrieved once (see
scripts/cache_rag_contexts.py) and saved in results/exp3_rag_contexts_cache.json.
Every configuration that uses RAG (Base+RAG, QLoRA+RAG) then reads the same
examples from that file, so the comparison is controlled, and no Qdrant or
LM Studio is needed during the runs (Colab included).

This module only uses the standard library on purpose.

    from src.rag.cache import load_cached_retriever
    agent = ReActLyricAgent(config, retriever_fn=load_cached_retriever(path))
"""

from __future__ import annotations

import json
import re
import statistics
import unicodedata
from pathlib import Path
from typing import Any, Callable

_WORD = re.compile(r"[^\W\d_]{3,}")


def normalize_prompt(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(str.maketrans("şţŞŢ", "șțȘȚ"))
    return re.sub(r"\s+", " ", text).strip().lower()


def load_cache(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "items" not in data:
        raise ValueError(f"{path} is not a RAG context cache (no 'items')")
    return data


def load_cached_retriever(path: str | Path) -> Callable[..., list[dict[str, Any]]]:
    """A retriever_fn for ReActLyricAgent that reads the frozen examples.

    It has the same signature as retrieve_context. Strategy, chunk size and
    top_k must match the cache: a silent mismatch would break the ablation.
    """
    data = load_cache(path)
    config = data.get("config", {})
    by_prompt = {normalize_prompt(it["prompt"]): it for it in data["items"]}

    def cached_retrieve(
        query: str,
        strategy: str = "evaluator",
        chunk_size: int | None = None,
        top_k: int = 3,
        **_: Any,
    ) -> list[dict[str, Any]]:
        if strategy == "llm_evaluator":
            strategy = "evaluator"
        expected = (config.get("strategy"), config.get("chunk_size"))
        if (strategy, chunk_size) != expected:
            raise ValueError(
                f"cache holds strategy={expected[0]}, chunk_size={expected[1]}; "
                f"agent asked strategy={strategy}, chunk_size={chunk_size}"
            )
        item = by_prompt.get(normalize_prompt(query))
        if item is None:
            raise KeyError(f"prompt not in RAG cache: {query[:80]!r}")
        return [dict(ex) for ex in item["examples"][:top_k]]

    cached_retrieve.cache_config = config  # type: ignore[attr-defined]
    return cached_retrieve


# ---------------------------------------------------------------- audit


def strictest_level(constraints: dict[str, Any]) -> str:
    """Name of the first filter level the retriever tries for these
    constraints (what "no relaxation" means for this prompt)."""
    active = {k for k, v in constraints.items() if v not in (None, "")}
    names = {
        "lines": "lines",
        "rhyme_scheme": "rhyme",
        "syllables_per_line": "syllables",
    }
    parts = [names[k] for k in names if k in active]
    return "+".join(parts) or "none"


def _words(text: str) -> set[str]:
    return set(_WORD.findall(normalize_prompt(text)))


def audit(
    items: list[dict[str, Any]], overlap_threshold: float = 0.5
) -> dict[str, Any]:
    """Numbers for the report: how well the frozen examples fit the request."""
    relaxed, syll_diffs, line_hits, scheme_hits = 0, [], [], []
    no_examples, llm_calls, latencies = 0, [], []
    empty, duplicates, close_matches = [], [], []
    levels: dict[str, int] = {}

    for it in items:
        c = it.get("constraints") or {}
        tr = it.get("trace") or {}
        exs = it.get("examples") or []
        level = tr.get("filter_level", "none")
        levels[level] = levels.get(level, 0) + 1
        if level != strictest_level(c):
            relaxed += 1
        if tr.get("no_relevant_examples") or not exs:
            no_examples += 1
        llm_calls.append(tr.get("llm_calls", 0))
        if tr.get("latency_ms") is not None:
            latencies.append(tr["latency_ms"])

        texts = [ex.get("text", "") for ex in exs]
        if len(set(texts)) < len(texts):
            duplicates.append(it["id"])
        prompt_words = _words(it.get("prompt", ""))
        for ex in exs:
            text = ex.get("text", "")
            if not text.strip():
                empty.append(it["id"])
                continue
            words = _words(text)
            if prompt_words and words:
                overlap = len(prompt_words & words) / len(prompt_words | words)
                if overlap >= overlap_threshold:
                    close_matches.append({"id": it["id"], "overlap": round(overlap, 2)})
            sylls = ex.get("syllables") or []
            if c.get("syllables_per_line") and sylls:
                syll_diffs.append(
                    abs(sum(sylls) / len(sylls) - c["syllables_per_line"])
                )
            if c.get("lines"):
                line_hits.append(ex.get("n_lines") == c["lines"])
            if c.get("rhyme_scheme"):
                scheme_hits.append(ex.get("rhyme_scheme") == c["rhyme_scheme"].upper())

    n = len(items)

    def pct(part, whole):
        return round(100 * part / whole, 1) if whole else None

    def quantile(values, q):
        if not values:
            return None
        values = sorted(values)
        return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]

    return {
        "prompts": n,
        "relaxed_filter_pct": pct(relaxed, n),
        "filter_levels": dict(sorted(levels.items())),
        "mean_abs_syllable_diff": (
            round(statistics.mean(syll_diffs), 2) if syll_diffs else None
        ),
        "examples_with_requested_lines_pct": pct(sum(line_hits), len(line_hits)),
        "examples_with_requested_scheme_pct": pct(sum(scheme_hits), len(scheme_hits)),
        "no_relevant_examples_pct": pct(no_examples, n),
        "avg_llm_calls": round(statistics.mean(llm_calls), 2) if llm_calls else None,
        "latency_ms_p50": quantile(latencies, 0.5),
        "latency_ms_p95": quantile(latencies, 0.95),
        "empty_examples": sorted(set(empty)),
        "duplicate_examples": duplicates,
        "close_to_prompt": close_matches,
    }


def format_audit(report: dict[str, Any]) -> str:
    lines = [
        f"Prompts: {report['prompts']}",
        f"Filters relaxed: {report['relaxed_filter_pct']}% "
        f"(levels: {report['filter_levels']})",
        f"Mean |syllables(example) - syllables(request)|: "
        f"{report['mean_abs_syllable_diff']}",
        f"Examples with the requested number of lines: "
        f"{report['examples_with_requested_lines_pct']}%",
        f"Examples with the requested rhyme scheme: "
        f"{report['examples_with_requested_scheme_pct']}%",
        f"Prompts without relevant examples: {report['no_relevant_examples_pct']}%",
        f"LLM calls per prompt: {report['avg_llm_calls']}; latency p50/p95: "
        f"{report['latency_ms_p50']}/{report['latency_ms_p95']} ms",
        f"Empty examples: {report['empty_examples'] or 'none'}; duplicates: "
        f"{report['duplicate_examples'] or 'none'}; too close to prompt: "
        f"{report['close_to_prompt'] or 'none'}",
    ]
    return "\n".join(lines)
