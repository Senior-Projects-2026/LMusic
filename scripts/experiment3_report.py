"""Export Experiment 3 data and figures from one scoring run."""

import csv
from collections import Counter
from statistics import mean

from scripts.experiment3_errors import example_blocks
from scripts.experiment3_figures import FILES, save_figures


def progress_rows(runs):
    # Hold early successes fixed to keep the same denominator at each attempt.
    return {
        config: [
            mean(s.trace[min(i, len(s.trace) - 1)]["violation_score"] for s in samples)
            for i in range(4)
        ]
        for config, samples in runs.items()
        if samples[0].trace
    }


def ratio(n, total):
    return 100 * n / total if total else None


def pair_stats(c):
    failed = c["unresolved"] + c["mismatch"]
    return {
        "matched_pairs": c["matched"],
        "failed_pairs": failed,
        "unresolved_pairs": c["unresolved"],
        "mismatched_pairs": c["mismatch"],
        "unresolved_failure_pct": ratio(c["unresolved"], failed),
        "mismatch_failure_pct": ratio(c["mismatch"], failed),
        "wrong_length_stanzas": c["wrong_length"],
    }


def write_csv(path, rows, loops, errors, progress):
    by_run = {(r["config"], r["tolerance"]): r for r in loops}
    fields = [
        *rows[0],
        *(k for k in loops[0] if k not in rows[0]),
        *pair_stats(Counter()),
        *(f"strict_attempt_{i}" for i in range(1, 5)),
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            config = row["config"]
            data = row | pair_stats(errors[config, row["stage"]])
            if row["stage"] == "final":
                data.update(by_run[config, row["tolerance"]])
                for i, value in enumerate(progress[config], 1):
                    data[f"strict_attempt_{i}"] = value
            writer.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in data.items()}
            )


def table(headers, rows):
    def fmt(v):
        if v is None:
            return "N/A"
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    def line(values):
        return "| " + " | ".join(map(fmt, values)) + " |"

    return "\n".join(
        [
            line(headers),
            line(["---"] + ["---:"] * (len(headers) - 1)),
            *(line(r) for r in rows),
        ]
    )


def markdown(runs, rows, loops, errors, progress, counts):
    parts = [
        "# Experiment 3 · Formal constraint adherence",
        "Six runs use the same 50 prompts and Llama-3.2-3B-Instruct. "
        "C0 and C1 are single generations. C2–C5 use ReAct with MCP checks. "
        "C3 and C5 share three cached examples per prompt (evaluator, "
        "eight-line chunks).",
        "[Full CSV](experiment3_summary.csv) · "
        "Regenerate with `python scripts/analyze_experiment3.py --report`.",
        f"![Strict accuracy by configuration](figures/{FILES[0]})",
        "## First attempt and selected output",
        "Full counts all 50 prompts. Constrained excludes two with no formal targets. "
        "The agent caps extracted lines at the requested length. "
        "Clean checks raw text. "
        "Component rates exclude unspecified targets. MAE measures the mean absolute "
        "syllable error per evaluated line. Other metrics are percentages.",
    ]
    for tol, heading in [(0, "Exact syllable counts"), (1, "Within one syllable")]:
        parts.extend(
            [
                f"### {heading}",
                table(
                    [
                        "Run",
                        "Stage",
                        "Full",
                        "Constrained",
                        "Lines",
                        "Syl. line",
                        "Syl. stanza",
                        "MAE",
                        "Rhyme pair",
                        "Rhyme stanza",
                        "Clean",
                    ],
                    (
                        [
                            r["config"],
                            r["stage"],
                            *(v for k, v in r.items() if k.endswith(("_pct", "_mae"))),
                        ]
                        for r in rows
                        if r["tolerance"] == tol
                    ),
                ),
            ]
        )
    parts.extend(
        [
            "## Refinement",
            "Gain is the change in full pass in percentage points. "
            "Improved measures the "
            "share of prompts with a lower selected penalty. Tolerance 1 re-scores the "
            "same outputs without changing the stopping rule or the selected attempt.",
            table(
                [
                    "Run",
                    "Tol",
                    "Mean attempts",
                    "Gain (pp)",
                    "First penalty",
                    "Selected penalty",
                    "Improved %",
                    "Repeat %",
                    "Stuck %",
                ],
                (
                    [
                        r[k]
                        for k in (
                            "config",
                            "tolerance",
                            "avg_iterations",
                            "pass_gain_pp",
                            "first_violation_score",
                            "final_violation_score",
                            "improved_pct",
                            "repeat_pct",
                            "stuck_pct",
                        )
                    ]
                    for r in loops
                ),
            ),
            "Repeat counts prompts with any consecutive repetition. Stuck counts those "
            "ending in a failed repetition under the original strict check.",
            f"![Mean strict penalty by attempt](figures/{FILES[1]})",
            table(
                ["Run", "Attempt 1", "Attempt 2", "Attempt 3", "Attempt 4"],
                ([k, *v] for k, v in progress.items()),
            ),
            "### Advisory sentiment",
            "Only explicit mood targets qualify. No target means N/A even if the tool "
            "returns true by default. Sentiment does not affect full pass.",
            table(
                ["Run", "First n", "Aligned %", "Selected n", "Aligned %"],
                (
                    [
                        r["config"],
                        r["first_sentiment_n"],
                        r["first_sentiment_pct"],
                        r["final_sentiment_n"],
                        r["final_sentiment_pct"],
                    ]
                    for r in loops
                    if not r["tolerance"]
                ),
            ),
            "## Rhyme errors",
            f"![Pair counts and percentages](figures/{FILES[2]})",
            "The pooled breakdown uses single and selected outputs only. "
            "A pair with one or two empty endings is unresolved. A mismatch has two "
            "known but distinct endings. Wrong-length stanzas supply "
            "no evaluated pairs.",
        ]
    )
    failed = counts["unresolved"] + counts["mismatch"]
    total = counts["matched"] + failed
    parts.extend(
        [
            table(
                ["Outcome", "Pairs", "% of evaluated pairs", "% of failures"],
                (
                    [
                        name,
                        counts[k],
                        ratio(counts[k], total),
                        None if k == "matched" else ratio(counts[k], failed),
                    ]
                    for k, name in [
                        ("matched", "Matched"),
                        ("unresolved", "Unresolved"),
                        ("mismatch", "Phonetic mismatch"),
                    ]
                ),
            ),
            f"**{failed} failures among {total} pairs.** The two "
            "percentage columns below use "
            "failed pairs within each row as their denominator.",
            table(
                [
                    "Run",
                    "Stage",
                    "Matched",
                    "Failed",
                    "Unresolved",
                    "Mismatch",
                    "Unresolved %",
                    "Mismatch %",
                    "Wrong length",
                ],
                (
                    [k, stage, *pair_stats(c).values()]
                    for (k, stage), c in errors.items()
                ),
            ),
            "### Unresolved endings",
            "Counts below refer to individual lines, once per stanza position. "
            "Both words in a failed pair may be unresolved. "
            "Categories use the local RoLEX lexicon.",
            table(
                ["Reason", "Lines"],
                (
                    [title, counts[key]]
                    for key, title in [
                        ("hyphen_absent", "Hyphenated form absent"),
                        ("other_absent", "Other absent word"),
                        ("ambiguous", "Multiple phonetic tails"),
                        ("unaligned", "Unaligned entry"),
                        ("no_word", "No word"),
                        ("local_mismatch", "Locally resolved despite empty saved tail"),
                    ]
                ),
            ),
            "## Selected examples",
            "These examples illustrate changes in formal penalties. Repeated words can "
            "satisfy a rhyme check without improving the lyrics.",
            *example_blocks(runs),
        ]
    )
    return "\n\n".join(parts) + "\n"


def write_report(folder, runs, rows, loops, errors):
    progress = progress_rows(runs)
    indexed = {(k, stage): c for k, stage, c in errors}
    counts = sum(
        (c for (k, stage), c in indexed.items() if stage != "first"), Counter()
    )
    final = [r for r in rows if r["stage"] != "first" and r["tolerance"] == 0]
    save_figures(folder / "figures", final, progress, counts)
    write_csv(folder / "experiment3_summary.csv", rows, loops, indexed, progress)
    (folder / "experiment3_summary.md").write_text(
        markdown(runs, rows, loops, indexed, progress, counts),
        encoding="utf-8",
        newline="\n",
    )
