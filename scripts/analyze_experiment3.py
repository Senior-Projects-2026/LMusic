"""Validate and score Experiment 3 runs without invoking a model."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiment3_errors import error_rows, example_blocks, print_errors  # noqa: E402
from scripts.experiment3_metrics import (  # noqa: E402
    percent,
    score_stanza,
    sentiment_alignment,
    summarize,
    violation_score,
)

MODEL = "unsloth/Llama-3.2-3B-Instruct"
ADAPTER = "llama-3.2-3b-lyrics-qlora"
FILES = {
    "C0": "baseline_outputs.json",
    "C1": "finetune_qlora/finetuned_outputs.json",
    "C2": "experiment3_full/exp3_base_norag.json",
    "C3": "experiment3_full/exp3_base_rag.json",
    "C4": "experiment3_full/exp3_qlora_norag.json",
    "C5": "experiment3_full/exp3_qlora_rag.json",
}
Record = dict[str, Any]


@dataclass
class Sample:
    golden: Record
    first_raw: str
    final_raw: str
    trace: list[Record]
    final_step: Record | None


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def check_fields(record: Record, **expected):
    for key, value in expected.items():
        if key not in record or record[key] != value:
            raise ValueError(f"{key}: expected {value!r}, got {record.get(key)!r}")


def by_id(rows: list[Record]) -> dict[int, Record]:
    indexed = {}
    for row in rows:
        key = row["id"]
        if type(key) is not int or key in indexed:
            raise ValueError(f"invalid or duplicate ID {key!r}")
        indexed[key] = row
    if set(indexed) != set(range(1, 51)):
        raise ValueError("expected exactly the 50 Golden Dataset IDs (1-50)")
    return indexed


def load_rows(config: str, data: Record) -> dict[int, Record]:
    if config in ("C0", "C1"):
        meta = data["metadata"]
        check_fields(meta, load_in_4bit=True, n_prompts=50)
        check_fields(meta["generation_config"], max_new_tokens=300, do_sample=False)
        if config == "C0":
            check_fields(meta["models"], **{"llama-3.2-3b": MODEL})
            return by_id([r for r in data["outputs"] if r["model"] == "llama-3.2-3b"])
        check_fields(meta, base_model=MODEL, system_prompt_used=False)
        if Path(meta["adapter_dir"]).name != ADAPTER:
            raise ValueError("unexpected adapter_dir")
        for row in data["outputs"]:
            check_fields(row, model="llama-3.2-3b-qlora")
        return by_id(data["outputs"])

    rag = config in ("C3", "C5")
    tuned = config in ("C4", "C5")
    check_fields(
        data["summary"],
        model_name=MODEL,
        backend="hf_local",
        load_in_4bit=True,
        adapter_path=f"adapters/{ADAPTER}" if tuned else None,
        max_new_tokens=300,
        temperature=0,
        use_system_prompt=False,
        max_iterations=4,
        syllable_tolerance=0,
        total_prompts=50,
        rag_enabled=rag,
        rag_strategy="evaluator" if rag else None,
        rag_chunk_size=8 if rag else None,
        rag_top_k=3 if rag else None,
        rag_cache="results/exp3_rag_contexts_cache.json" if rag else None,
    )
    return by_id(data["results"])


def validate_sample(gold: Record, row: Record, examples: list[Record] | None) -> Sample:
    check_fields(row, prompt=gold["prompt"], theme=gold["theme"])
    constraints = gold["expected_constraints"]
    if examples is None:  # Zero-shot runs have one output and no agent history.
        check_fields(row, expected_constraints=constraints)
        raw = row["output"]
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("empty or invalid output")
        return Sample(gold, raw, raw, [], None)

    check_fields(row, constraints=constraints)
    if row["retrieved_examples"] != examples:
        raise ValueError("retrieved_examples differ from expected RAG context")
    trace = row["trace"]
    if not isinstance(trace, list) or not 1 <= len(trace) <= 4:
        raise ValueError("expected 1-4 trace steps")
    check_fields(row, iterations_used=len(trace), passed=trace[-1]["passed"])
    if any(t["passed"] for t in trace[:-1]) or (not row["passed"] and len(trace) < 4):
        raise ValueError("inconsistent stopping iteration")
    for i, step in enumerate(trace, 1):
        check_fields(step, iteration=i)
        lines = step["candidate_lines"]
        if not isinstance(lines, list) or not all(isinstance(s, str) for s in lines):
            raise ValueError(f"step {i}: invalid candidate_lines")
        raw = step["raw_generation"]
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"step {i}: invalid raw_generation")
        if type(step["violation_score"]) is not int or step["violation_score"] < 0:
            raise ValueError(f"step {i}: invalid violation_score")
        if not isinstance(step["repeated_previous"], bool):
            raise ValueError(f"step {i}: invalid repeated_previous")
        if not isinstance(step["passed"], bool):
            raise ValueError(f"step {i}: invalid verdict")
        if "syllables_per_line" in constraints:
            syllables = step["syllable_report"]
            if not syllables or len(syllables["lines"]) != len(lines):
                raise ValueError(f"step {i}: missing syllable_report")
            for line, counts in zip(lines, syllables["lines"]):
                target = constraints["syllables_per_line"]
                check_fields(
                    counts,
                    text=line,
                    target_syllables=target,
                    difference=counts["actual_syllables"] - target,
                )
        scheme = constraints.get("rhyme_scheme")
        if scheme and len(lines) == len(scheme):
            report = step["rhyme_report"]
            if not report or len(report["endings"]) != len(lines):
                raise ValueError(f"step {i}: missing rhyme endings")
            check_fields(report, scheme=scheme)
            if not isinstance(report["failed_pairs"], list):
                raise ValueError(f"step {i}: invalid failed_pairs")

    # The agent returns the first minimum-score candidate if no step passes.
    final = (
        trace[-1]
        if row["passed"]
        else min(
            (t for t in trace if t["candidate_lines"]),
            key=lambda t: t["violation_score"],
            default=None,
        )
    )
    if final is None or row["lines"] != final["candidate_lines"]:
        raise ValueError("returned lines do not match the selected iteration")
    return Sample(
        gold, trace[0]["raw_generation"], final["raw_generation"], trace, final
    )


def load_experiment(root: Path = ROOT, *, allow_partial: bool = False):
    results = root / "results"
    location = "golden_dataset.json"
    runs = {}
    try:
        golden = by_id(read_json(root / "data" / location))
        cache = None
        for config, filename in FILES.items():
            path = results / filename
            if allow_partial and not path.exists():
                continue
            location = f"{config} ({filename})"
            rows = load_rows(config, read_json(path))
            rag = config in ("C3", "C5")
            if rag and cache is None:
                source = read_json(results / "exp3_rag_contexts_cache.json")
                check_fields(
                    source["config"], strategy="evaluator", chunk_size=8, top_k=3
                )
                cache = by_id(source["items"])
            runs[config] = []
            for key, gold in golden.items():
                location = f"{config} ID {key}"
                examples = None if config in ("C0", "C1") else []
                if rag:
                    check_fields(
                        cache[key],
                        prompt=gold["prompt"],
                        constraints=gold["expected_constraints"],
                    )
                    examples = cache[key]["examples"]
                    if not isinstance(examples, list) or len(examples) != 3:
                        raise ValueError("expected 3 cached examples")
                runs[config].append(validate_sample(gold, rows[key], examples))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"{location}: {exc}") from exc
    if not runs:
        raise ValueError("no Experiment 3 runs found")
    return runs


def metric_rows(runs: dict[str, list[Sample]]):
    """Zero-shot runs have one result shared by both comparison points."""
    for config, samples in runs.items():
        stages = ("first", "final") if samples[0].trace else ("single",)
        for stage in stages:
            scores = []
            for sample in samples:
                first = stage == "first"
                scores.append(
                    score_stanza(
                        sample.first_raw if first else sample.final_raw,
                        sample.golden["expected_constraints"],
                        sample.trace[0] if first else sample.final_step,
                    )
                )
            for tolerance in (0, 1):
                yield {
                    "config": config,
                    "stage": stage,
                    "tolerance": tolerance,
                    **summarize(scores, tolerance),
                }


def loop_rows(runs: dict[str, list[Sample]], rows: list[Record]):
    """Compare the first attempt to the returned stanza, not the last retry."""
    rates = {
        (r["config"], r["stage"], r["tolerance"]): r["full_pass_pct"] for r in rows
    }
    for config, samples in runs.items():
        if not samples[0].trace:
            continue
        first = [s.trace[0] for s in samples]
        final = [s.final_step for s in samples]
        # Repetition describes the recorded trajectory, fixed at tol=0.
        repeated = percent(
            any(t["repeated_previous"] for t in s.trace[1:]) for s in samples
        )
        stuck = percent(
            len(s.trace) > 1
            and s.trace[-1]["repeated_previous"]
            and not s.trace[-1]["passed"]
            for s in samples
        )
        initial_mood, initial_n = sentiment_alignment(first)
        final_mood, final_n = sentiment_alignment(final)
        for tol in (0, 1):
            before = [violation_score(t, tol) for t in first]
            after = [violation_score(t, tol) for t in final]
            initial_rate = rates[config, "first", tol]
            final_rate = rates[config, "final", tol]
            yield {
                "config": config,
                "tolerance": tol,
                "avg_iterations": mean(len(s.trace) for s in samples),
                "first_pass_pct": initial_rate,
                "post_react_pass_pct": final_rate,
                "pass_gain_pp": final_rate - initial_rate,
                "first_violation_score": mean(before),
                "final_violation_score": mean(after),
                "improved_pct": percent(b < a for a, b in zip(before, after)),
                "repeat_pct": repeated,
                "stuck_pct": stuck,
                "first_sentiment_pct": initial_mood,
                "first_sentiment_n": initial_n,
                "final_sentiment_pct": final_mood,
                "final_sentiment_n": final_n,
            }


def print_loop_metrics(rows):
    if not rows:
        return
    print("\nReAct/MCP on saved runs. Tol=1 re-scores the same outputs.")
    print("Run Tol  Iters  Gain(pp)  Score1  Final  Improved%  Repeat%  Stuck%")
    for r in rows:
        print(
            f"{r['config']:<4}{r['tolerance']:>3}{r['avg_iterations']:7.2f}"
            f"{r['pass_gain_pp']:+10.2f}{r['first_violation_score']:8.2f}"
            f"{r['final_violation_score']:7.2f}{r['improved_pct']:11.2f}"
            f"{r['repeat_pct']:9.2f}{r['stuck_pct']:8.2f}"
        )
    print("Improved = lower violation score. Repeat = any consecutive repeat.")
    print("Stuck = last attempt repeated the previous stanza and failed at tol=0.")
    print("\nAdvisory sentiment alignment (first -> final, n = targeted prompts)")
    for row in rows:
        if row["tolerance"] == 0:
            values = []
            for stage in ("first", "final"):
                pct = row[f"{stage}_sentiment_pct"]
                label = "N/A" if pct is None else f"{pct:.2f}%"
                values.append(f"{label} (n={row[f'{stage}_sentiment_n']})")
            print(row["config"], " -> ".join(values))


def print_metrics(rows):
    print("\nPercentages except MAE (syllables). Single = first and final.")
    print(
        "Run Stage  Tol    Full   Constr  Lines   Syl/L   Syl/S     MAE"
        "   Rhy/P   Rhy/S   Clean"
    )
    for row in rows:
        values = [v for k, v in row.items() if k.endswith(("_pct", "_mae"))]
        cells = "".join(f"{v:8.2f}" if v is not None else "     N/A" for v in values)
        print(f"{row['config']:<4}{row['stage']:<7}{row['tolerance']:>3}{cells}")
    print(
        "Constr = Full on constrained prompts only. L = line, S = stanza,"
        " P = evaluated pair."
    )
    print("Line count uses extracted lines capped at the target. Clean uses raw text.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Skip missing run files, keeping all other checks.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Check inputs without scoring or loading RoLEX.",
    )
    parser.add_argument(
        "--examples",
        action="store_true",
        help="Also show the selected before/after and failure cases.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Write the complete CSV, Markdown and PNG reports.",
    )
    args = parser.parse_args()
    if args.report and (args.validate_only or args.allow_partial):
        parser.error("--report requires a full scoring run")
    try:
        runs = load_experiment(allow_partial=args.allow_partial)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for config in FILES:
        if config not in runs:
            print(f"{config}: missing (skipped)")
            continue
        samples = runs[config]
        print(
            f"{config}: {len(samples)} responses, "
            f"{sum(len(s.trace) for s in samples)} agent iterations"
        )
    print(f"Validated {sum(map(len, runs.values()))} responses.")
    if not args.validate_only:
        try:
            rows = list(metric_rows(runs))
            print_metrics(rows)
            loops = list(loop_rows(runs, rows))
            errors = list(error_rows(runs))
            print_loop_metrics(loops)
            print_errors(errors)
            if args.report:
                from scripts.experiment3_report import write_report

                write_report(ROOT / "results", runs, rows, loops, errors)
                print("Report written to results/experiment3_summary.md")
            if args.examples:
                for block in example_blocks(runs):
                    print("\n" + block)
        except (ValueError, OSError, ImportError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
