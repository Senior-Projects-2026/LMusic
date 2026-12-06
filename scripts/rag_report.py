"""Aggregate captured/scored cases without hiding missing data."""

from __future__ import annotations

import csv
import io
import statistics

from scripts.evaluate_rag import digest, read_json, save

METRICS = ("context_precision", "context_recall", "context_relevancy")


def mean(values):
    return statistics.mean(values) if values else None


def percentile95(values):
    if not values:
        return None
    import math

    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def report_run(workspace, repeat=1, score_name="default", output=None):
    import re

    if not re.fullmatch(r"[A-Za-z0-9_-]+", score_name):
        raise ValueError("Invalid score name")
    run = workspace / "runs" / f"repeat_{repeat}"
    meta = read_json(run / "metadata.json")
    prepared = read_json(workspace / "prepared.json")
    if digest(workspace / "prepared.json") != meta["prepared_sha256"]:
        raise ValueError("Prepared metadata changed since capture")
    score_dir = run / "scores" / score_name
    score_meta_path = score_dir / "metadata.json"
    score_meta = read_json(score_meta_path) if score_meta_path.exists() else None
    if score_meta and score_meta["capture_metadata_sha256"] != digest(
        run / "metadata.json"
    ):
        raise ValueError("Score metadata belongs to another capture")
    groups = []
    incomplete_metrics = False
    for strategy in meta["strategies"]:
        for size in meta["chunk_sizes"]:
            row = {
                "strategy": strategy,
                "chunk_size": size,
                "expected": len(meta["ids"]),
                "captured": 0,
                "retrieval_errors": 0,
                "no_contexts": 0,
                "fallbacks": 0,
                "unscored": 0,
            }
            values = {name: [] for name in METRICS}
            statuses = {name: {} for name in METRICS}
            latencies, llm_calls = [], []
            success = 0
            for golden_id in meta["ids"]:
                name = f"{golden_id}_{strategy}_{size}.json"
                case_path = run / "cases" / name
                if not case_path.exists():
                    continue
                case = read_json(case_path)
                row["captured"] += 1
                if case["status"] != "ok":
                    row["retrieval_errors"] += 1
                    continue
                success += 1
                row["no_contexts"] += int(not case["hits"])
                trace = case.get("trace", {})
                row["fallbacks"] += int("fallback" in trace)
                if "latency_ms" in trace:
                    latencies.append(trace["latency_ms"])
                if "llm_calls" in trace:
                    llm_calls.append(trace["llm_calls"])
                path = score_dir / name
                if not score_meta or not path.exists():
                    row["unscored"] += 1
                    incomplete_metrics = True
                    continue
                if score_meta["case_sha256"].get(name) != digest(case_path):
                    raise ValueError(
                        f"Stale scores for {name}; score again under a new name"
                    )
                score = read_json(path)
                for metric in METRICS:
                    status = score["status"][metric]
                    statuses[metric][status] = statuses[metric].get(status, 0) + 1
                    if status == "ok":
                        value = score["scores"][metric]
                        if not isinstance(value, (int, float)) or not 0 <= value <= 1:
                            raise ValueError(f"Invalid score in {name}")
                        values[metric].append(value)
                    elif status not in ("no_contexts", "no_positive_references"):
                        incomplete_metrics = True
            row["missing"] = row["expected"] - row["captured"]
            row["successful"] = success
            row["no_context_rate"] = row["no_contexts"] / success if success else None
            row["latency_p50_ms"] = statistics.median(latencies) if latencies else None
            row["latency_p95_ms"] = percentile95(latencies)
            row["mean_llm_calls"] = mean(llm_calls)
            for metric in METRICS:
                row[metric] = mean(values[metric])
                row[f"{metric}_n"] = len(values[metric])
            # Separate retrieval utility: empty returns supply no usable context.
            # This is NOT a RAGAS score and does not replace null metric values.
            covered = len(values["context_relevancy"]) + statuses[
                "context_relevancy"
            ].get("no_contexts", 0)
            row["relevance_utility"] = (
                sum(values["context_relevancy"]) / success
                if success and covered == success
                else None
            )
            row["metric_status"] = statuses
            groups.append(row)
    full_ids = len(meta["ids"]) == 50 and len(set(meta["ids"])) == 50
    full_matrix = set(meta["strategies"]) == {"standard", "hyde", "evaluator"} and set(
        meta["chunk_sizes"]
    ) == {2, 4, 8}
    complete = all(
        not (r["missing"] or r["retrieval_errors"] or r["fallbacks"]) for r in groups
    )
    ready = bool(
        score_meta
        and score_meta["references_sha256"]
        and not incomplete_metrics
        and complete
    )
    candidate = None
    observed_leader = None
    relevance_complete = all(
        not row["missing"]
        and not row["retrieval_errors"]
        and row["relevance_utility"] is not None
        for row in groups
    )
    if relevance_complete:
        best = min(
            groups,
            key=lambda row: (
                -row["relevance_utility"],
                row["latency_p50_ms"] or float("inf"),
            ),
        )
        observed_leader = {
            "strategy": best["strategy"],
            "chunk_size": best["chunk_size"],
            "relevance_utility": best["relevance_utility"],
            "basis": "Context Relevancy only; not a validated production winner",
            "context_precision": best["context_precision"],
            "context_recall": best["context_recall"],
        }
    has_useful_context = any((row["relevance_utility"] or 0) > 0 for row in groups)
    if (
        ready
        and full_ids
        and full_matrix
        and not prepared.get("poem_limit")
        and has_useful_context
    ):
        ranked = sorted(
            groups,
            key=lambda r: (
                -(r["relevance_utility"] or 0),
                -(r["context_recall"] or 0),
                -(r["context_precision"] or 0),
                r["latency_p50_ms"] or float("inf"),
            ),
        )
        candidate = {
            "strategy": ranked[0]["strategy"],
            "chunk_size": ranked[0]["chunk_size"],
        }
    result = {
        "scope": prepared.get("scope", "unknown"),
        "golden_ids": meta["ids"],
        "capture_metadata_sha256": digest(run / "metadata.json"),
        "scoring_metadata_sha256": digest(score_meta_path) if score_meta else None,
        "corpus_counts": prepared["counts"],
        "configurations": groups,
        "recommendation": candidate,
        "observed_relevancy_leader": observed_leader,
        "recommendation_status": "provisional_needs_calibration_and_repeats"
        if candidate
        else "not_ready",
        "limitations": [
            "Precision/recall are poem-level and relative to reviewed reference pool.",
            "Metric means exclude nulls; see counts and statuses for coverage.",
            "Relevance utility separately accounts for empty returns.",
            "One run/shared model cannot establish a final production winner.",
        ],
    }
    result["reference_kind"] = (
        score_meta.get("reference_kind", "unspecified") if score_meta else "pending"
    )
    result["reference_annotation"] = (
        score_meta.get("reference_annotation") if score_meta else None
    )
    if result["reference_kind"] == "ai_labeled":
        result["limitations"][0] = (
            "Precision/recall use AI-labeled pooled excerpts at poem level, "
            "not human-validated gold."
        )
        result["limitations"].append(
            "AI reference decisions are not human-validated; "
            "labeling and judging errors may be correlated."
        )
        annotation = result["reference_annotation"]
        if annotation:
            result["limitations"].append(
                f"Reference labeler: {annotation['model_tag']}. "
                f"Context Relevancy judge: {score_meta['judge_tag']}."
            )
        if candidate:
            result["recommendation_status"] = (
                "provisional_ai_references_needs_calibration_and_repeats"
            )
    fallback_count = sum(row["fallbacks"] for row in groups)
    if fallback_count:
        result["limitations"].append(
            f"{fallback_count} retrieval(s) used a fallback strategy. "
            "The strict recommendation gate requires none; "
            "observed scores remain available."
        )
    output = output or run / "report" / score_name
    output.mkdir(parents=True, exist_ok=True)
    save(output / "summary.json", result)
    columns = [k for k in groups[0] if k != "metric_status"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows({k: r[k] for k in columns} for r in groups)
    (output / "comparison.csv").write_text(buffer.getvalue(), encoding="utf-8")
    lines = [
        "# Experiment 2 comparison",
        "",
        f"Scope: **{result['scope']}**; queries: {len(meta['ids'])}.",
        f"Reference labels: **{result['reference_kind']}**.",
        "",
        "| Strategy | Lines | Captured/expected | Errors | Fallbacks "
        "| Precision (n) | Recall (n) | Relevancy (n) | Empty | p50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in groups:
        cells = [
            f"{row[m]:.3f} ({row[m + '_n']})"
            if row[m] is not None
            else f"pending/undefined ({row[m + '_n']})"
            for m in METRICS
        ]
        lines.append(
            f"| {row['strategy']} | {row['chunk_size']} | "
            f"{row['captured']}/{row['expected']} | {row['retrieval_errors']} | "
            f"{row['fallbacks']} | "
            + " | ".join(cells)
            + f" | {row['no_contexts']} | {row['latency_p50_ms']} |"
        )
    lines.extend(
        [
            "",
            (
                f"Observed leader on Context Relevancy utility: "
                f"**{observed_leader['strategy']} + "
                f"{observed_leader['chunk_size']} lines** "
                f"({observed_leader['relevance_utility']:.3f}). "
                "Single-run result; see reference provenance and limitations below."
            )
            if observed_leader
            else "Observed leader: unavailable until coverage is complete.",
            "",
            f"Recommendation: **{result['recommendation_status']}**.",
            "",
            *[f"- {text}" for text in result["limitations"]],
            "",
        ]
    )
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    return result
