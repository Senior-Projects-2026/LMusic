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
    parser.add_argument("--max-iterations", type=int, default=4)
    parser.add_argument("--tolerance", type=int, default=0)
    parser.add_argument("--no-rag", action="store_true")
    parser.add_argument(
        "--rag-strategy",
        choices=["standard", "hyde", "evaluator", "llm_evaluator"],
        default="evaluator",
    )
    parser.add_argument("--rag-chunk-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only first N prompts")
    args = parser.parse_args()

    items = load_golden_dataset(args.dataset)
    if args.limit is not None:
        items = items[: args.limit]

    config = AgentConfig(
        backend=args.backend,
        model_name=args.model_name,
        base_url=args.base_url,
        adapter_path=args.adapter_path,
        max_iterations=args.max_iterations,
        syllable_tolerance=args.tolerance,
        use_rag=not args.no_rag,
        rag_strategy=args.rag_strategy,
        rag_chunk_size=args.rag_chunk_size,
    )
    agent = ReActLyricAgent(config=config)

    results: list[dict[str, Any]] = []
    first_pass_hits = 0
    final_pass_hits = 0
    total_iterations = 0

    for idx, item in enumerate(items, 1):
        prompt = item["prompt"]
        constraints = item.get("expected_constraints") or item.get("constraints") or {}
        res = agent.generate(prompt=prompt, constraints=constraints)

        if res.trace and res.trace[0].passed:
            first_pass_hits += 1
        if res.passed:
            final_pass_hits += 1
        total_iterations += res.iterations_used

        record = {
            "id": item.get("id", idx),
            "theme": item.get("theme", ""),
            **res.to_dict(),
        }
        results.append(record)
        status = "PASS" if res.passed else "FAIL"
        print(f"[{idx}/{len(items)}] id={record['id']} -> {status} (iters={res.iterations_used})")

    n = len(results)
    summary = {
        "model_name": args.model_name,
        "adapter_path": args.adapter_path,
        "rag_enabled": not args.no_rag,
        "rag_strategy": args.rag_strategy if not args.no_rag else None,
        "rag_chunk_size": args.rag_chunk_size if not args.no_rag else None,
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
