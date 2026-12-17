"""Evaluate the ReAct + RAG + Fine-Tuned SLM agent against the Golden Dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.react_agent import AgentConfig, ReActLyricAgent

DEFAULT_DATASET = REPO_ROOT / "data" / "golden_dataset.json"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "agent_evaluation.json"


def load_golden_dataset(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("prompts", "items", "data", "dataset"):
            if key in raw and isinstance(raw[key], list):
                return raw[key]
    raise ValueError(f"Unrecognized golden dataset format in {path}")


def load_rag_cache(
    path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Load precomputed RAG contexts indexed by prompt id and/or prompt text."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    by_id: dict[str, list[dict[str, Any]]] = {}
    by_prompt: dict[str, list[dict[str, Any]]] = {}

    entries: list[dict[str, Any]] | None = None
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        for key in ("results", "items", "contexts", "entries", "prompts"):
            if key in raw and isinstance(raw[key], list):
                entries = raw[key]
                break
        if entries is None:
            for k, v in raw.items():
                if k in ("metadata", "summary", "config"):
                    continue
                if isinstance(v, list):
                    examples = v
                elif isinstance(v, dict) and isinstance(v.get("examples"), list):
                    examples = v["examples"]
                else:
                    continue
                by_id[str(k)] = examples
                by_prompt[str(k).strip()] = examples
                if isinstance(v, dict) and isinstance(v.get("prompt"), str):
                    by_prompt[v["prompt"].strip()] = examples
            if not by_id and not by_prompt:
                raise ValueError(f"Unrecognized RAG cache format in {path}")
            return by_id, by_prompt

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        examples = entry.get("examples")
        if examples is None:
            examples = entry.get("retrieved_examples", [])
        if not isinstance(examples, list):
            raise ValueError(f"Invalid examples list in RAG cache entry: {entry!r}")
        if entry.get("id") is not None:
            by_id[str(entry["id"])] = examples
        if isinstance(entry.get("prompt"), str):
            by_prompt[entry["prompt"].strip()] = examples

    return by_id, by_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ReActLyricAgent on Golden Dataset")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--backend",
        choices=["openai_compatible", "hf_local"],
        default="openai_compatible",
    )
    parser.add_argument("--model-name", default="llama-3.2-3b-instruct")
    parser.add_argument("--base-url", default="http://localhost:1234/v1")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load HF base model in 4-bit NF4 (recommended on Colab T4 to match QLoRA training).",
    )
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument(
        "--no-system-prompt",
        action="store_true",
        help="Omit the system message (matches finetune_qlora.ipynb when SYSTEM_PROMPT=None).",
    )
    parser.add_argument("--max-iterations", type=int, default=4)
    parser.add_argument("--tolerance", type=int, default=0)
    parser.add_argument("--no-rag", action="store_true")
    parser.add_argument(
        "--rag-cache",
        type=Path,
        default=None,
        help="JSON file with precomputed RAG examples for controlled ablation without Qdrant/LM Studio.",
    )
    parser.add_argument(
        "--rag-strategy",
        choices=["standard", "hyde", "evaluator", "llm_evaluator"],
        default="evaluator",
    )
    parser.add_argument("--rag-chunk-size", type=int, default=8)
    parser.add_argument("--rag-top-k", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only first N prompts")
    args = parser.parse_args()

    if args.no_rag and args.rag_cache is not None:
        parser.error("Cannot combine --no-rag with --rag-cache.")

    items = load_golden_dataset(args.dataset)
    if args.limit is not None:
        items = items[: args.limit]

    retriever_fn = None
    current_item_id: str | None = None
    if args.rag_cache is not None:
        cache_by_id, cache_by_prompt = load_rag_cache(args.rag_cache)

        def cached_retriever(
            query: str,
            strategy: str = "evaluator",
            chunk_size: int | None = 8,
            top_k: int = 3,
            n_lines: int | None = None,
            rhyme_scheme: str | None = None,
            syllables: int | None = None,
        ) -> list[dict[str, Any]]:
            if current_item_id is not None and current_item_id in cache_by_id:
                return cache_by_id[current_item_id][:top_k]
            key = query.strip()
            if key in cache_by_prompt:
                return cache_by_prompt[key][:top_k]
            raise KeyError(
                f"Prompt id={current_item_id!r} not found in RAG cache {args.rag_cache}"
            )

        retriever_fn = cached_retriever

    config = AgentConfig(
        backend=args.backend,
        model_name=args.model_name,
        base_url=args.base_url,
        adapter_path=args.adapter_path,
        load_in_4bit=args.load_in_4bit,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        use_system_prompt=not args.no_system_prompt,
        max_iterations=args.max_iterations,
        syllable_tolerance=args.tolerance,
        use_rag=not args.no_rag,
        rag_strategy=args.rag_strategy,
        rag_chunk_size=args.rag_chunk_size,
        rag_top_k=args.rag_top_k,
    )
    agent = ReActLyricAgent(config=config, retriever_fn=retriever_fn)

    results: list[dict[str, Any]] = []
    first_pass_hits = 0
    final_pass_hits = 0
    total_iterations = 0

    for idx, item in enumerate(items, 1):
        prompt = item["prompt"]
        constraints = item.get("expected_constraints") or item.get("constraints") or {}
        item_id = item.get("id", idx)
        current_item_id = str(item_id)
        res = agent.generate(prompt=prompt, constraints=constraints)

        if res.trace and res.trace[0].passed:
            first_pass_hits += 1
        if res.passed:
            final_pass_hits += 1
        total_iterations += res.iterations_used

        record = {
            "id": item_id,
            "theme": item.get("theme", ""),
            **res.to_dict(),
        }
        results.append(record)
        status = "PASS" if res.passed else "FAIL"
        print(f"[{idx}/{len(items)}] id={record['id']} -> {status} (iters={res.iterations_used})")

    n = len(results)
    summary = {
        "backend": args.backend,
        "model_name": args.model_name,
        "adapter_path": args.adapter_path,
        "load_in_4bit": args.load_in_4bit if args.backend == "hf_local" else None,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "use_system_prompt": not args.no_system_prompt,
        "rag_enabled": not args.no_rag,
        "rag_strategy": args.rag_strategy if not args.no_rag else None,
        "rag_chunk_size": args.rag_chunk_size if not args.no_rag else None,
        "rag_top_k": args.rag_top_k if not args.no_rag else None,
        "rag_cache": str(args.rag_cache) if args.rag_cache else None,
        "max_iterations": args.max_iterations,
        "syllable_tolerance": args.tolerance,
        "total_prompts": n,
        "first_pass_pct": round(100 * first_pass_hits / n, 1) if n else 0.0,
        "post_react_pass_pct": round(100 * final_pass_hits / n, 1) if n else 0.0,
        "avg_iterations": round(total_iterations / n, 2) if n else 0.0,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n### ReAct Agent Evaluation Summary\n")
    for k, v in summary.items():
        print(f"- **{k}**: {v}")
    print(f"\nSaved detailed report to {args.output}")


if __name__ == "__main__":
    main()