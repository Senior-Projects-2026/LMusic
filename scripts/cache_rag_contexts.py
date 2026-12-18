"""Retrieve the RAG examples for every golden prompt once and freeze them.

    python scripts/cache_rag_contexts.py                 # evaluator, chunks of 8
    python scripts/cache_rag_contexts.py --audit-only    # recompute the audit

Writes results/exp3_rag_contexts_cache.json: per prompt the exact examples
(text, author, title, n_lines, rhyme_scheme, syllables, score) and the trace
(query, filter_level, llm_calls, latency_ms, no_relevant_examples), plus an
audit of how well the examples fit the requested form. The file is saved
after every prompt, so an interrupted run continues where it stopped.

Needs LM Studio (bge-m3 + the chat model for the evaluator) and the index in
data/qdrant/. Stop the MCP server first if it holds the same folder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.cache import audit, format_audit, load_cache  # noqa: E402

DEFAULT_DATASET = REPO_ROOT / "data" / "golden_dataset.json"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "exp3_rag_contexts_cache.json"
EXAMPLE_KEYS = (
    "text",
    "author",
    "title",
    "source_url",
    "n_lines",
    "rhyme_scheme",
    "syllables",
    "score",
)
TRACE_KEYS = ("query", "filter_level", "llm_calls", "latency_ms", "timings_ms")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)  # never leaves a half-written cache


def cache_item(golden: dict, result, use_form: bool) -> dict:
    c = golden.get("expected_constraints") or {}
    examples = [
        {k: ex.get(k) for k in EXAMPLE_KEYS} for ex in result.to_dict()["examples"]
    ]
    trace = {k: result.trace.get(k) for k in TRACE_KEYS}
    trace["no_relevant_examples"] = bool(result.trace.get("no_relevant_examples"))
    if "fallback" in result.trace:
        trace["fallback"] = result.trace["fallback"]
    return {
        "id": golden["id"],
        "prompt": golden["prompt"],
        "theme": golden.get("theme", ""),
        "constraints": c if use_form else {},
        "examples": examples,
        "trace": trace,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--strategy", default="evaluator")
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--no-form-filters",
        action="store_true",
        help="do not pass lines / rhyme / syllables to the retriever",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--restart", action="store_true", help="ignore an existing cache and start over"
    )
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args(argv)

    if args.audit_only:
        data = load_cache(args.output)
        data["audit"] = audit(data["items"])
        write_json(args.output, data)
        print(format_audit(data["audit"]))
        return 0

    from src.rag.config import get_settings
    from src.rag.retriever import STRATEGY_ALIASES, Retriever

    settings = get_settings()
    strategy = STRATEGY_ALIASES.get(args.strategy, args.strategy)
    golden = json.loads(args.dataset.read_text(encoding="utf-8"))[: args.limit]
    config = {
        "strategy": strategy,
        "chunk_size": args.chunk_size,
        "top_k": args.top_k,
        "form_filters": not args.no_form_filters,
        "embed_model": settings.embed_model,
        "chat_model": settings.chat_model,
        "dataset": str(args.dataset.relative_to(REPO_ROOT))
        if args.dataset.is_relative_to(REPO_ROOT)
        else str(args.dataset),
    }

    data = {"config": config, "items": []}
    if args.output.exists() and not args.restart:
        previous = load_cache(args.output)
        same = {
            k: previous["config"].get(k)
            for k in ("strategy", "chunk_size", "top_k", "form_filters")
        }
        if same != {k: config[k] for k in same}:
            parser.error(f"{args.output} was built with {same}; use --restart")
        data = previous
        data["config"].update(config)
    done = {it["id"] for it in data["items"]}

    retriever = Retriever.from_settings(settings)
    try:
        print("warming up (first LLM call after loading is slow)...")
        retriever.retrieve("test", strategy, args.chunk_size, 1)
        for n, g in enumerate(golden, 1):
            if g["id"] in done:
                continue
            c = g.get("expected_constraints") or {}
            form = (
                {}
                if args.no_form_filters
                else {
                    "n_lines": c.get("lines"),
                    "rhyme_scheme": c.get("rhyme_scheme"),
                    "syllables": c.get("syllables_per_line"),
                }
            )
            started = time.perf_counter()
            result = retriever.retrieve(
                g["prompt"], strategy, args.chunk_size, args.top_k, **form
            )
            item = cache_item(g, result, not args.no_form_filters)
            data["items"].append(item)
            data["items"].sort(key=lambda it: it["id"])
            data["config"]["created_at"] = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            write_json(args.output, data)
            print(
                f"[{n}/{len(golden)}] id={g['id']} examples={len(item['examples'])} "
                f"level={item['trace']['filter_level']} "
                f"llm={item['trace']['llm_calls']} "
                f"{time.perf_counter() - started:.1f}s"
            )
    finally:
        retriever.close()

    data["audit"] = audit(data["items"])
    write_json(args.output, data)
    print("\n" + format_audit(data["audit"]))
    print(f"\nSaved {len(data['items'])} prompts -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
