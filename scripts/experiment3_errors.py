"""Rhyme diagnostics and selected formal improvements/failures for Experiment 3."""

import os
import re
from collections import Counter
from pathlib import Path

from scripts.experiment3_metrics import extract_lines
from src.tools import rhymes


def ending_reason(line, lexicon):
    """Diagnose empty tails with the same tokenization as the frozen checker."""
    words = re.findall(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*", rhymes._normalize(line))
    if not words:
        return "no_word"
    word = words[-1]
    variants = lexicon.get(word)
    if not variants:
        return "hyphen_absent" if "-" in word else "other_absent"
    if len(variants - {""}) > 1:
        return "ambiguous"
    if "" in variants:
        return "unaligned"
    return "local_mismatch"


def classify_report(lines, report, lexicon):
    """Count failed pairs once, even when both words are unresolved."""
    if report.get("error"):
        raise ValueError(report["error"])
    endings = report["endings"]
    if len(lines) != len(endings):
        raise ValueError("Invalid rhyme ending count")
    counts = Counter()
    unresolved_lines = set()
    for pair in report["failed_pairs"]:
        i, j = pair["expected_line"], pair["actual_line"]
        if not (0 <= i < j < len(lines)):
            raise ValueError("Invalid failed pair indices")
        missing = {idx for idx in (i, j) if endings[idx] == ""}
        if missing:
            counts["unresolved"] += 1
            unresolved_lines.update(missing)
        elif endings[i] != endings[j]:
            counts["mismatch"] += 1
        else:
            raise ValueError("Identical resolved endings marked as a failed pair")
    for idx in unresolved_lines:
        counts[ending_reason(lines[idx], lexicon)] += 1
    return counts


def error_rows(runs):
    """Separate snapshots. Never pool first and final as independent prompts."""
    path = Path(os.environ.get("LMUSIC_ROLEX_PATH", rhymes._DEFAULT_LEXICON))
    lexicon = rhymes._load_lexicon(str(path.resolve()))
    for config, samples in runs.items():
        stages = ("first", "final") if samples[0].trace else ("single",)
        for stage in stages:
            counts = Counter()
            for sample in samples:
                constraints = sample.golden["expected_constraints"]
                scheme = constraints.get("rhyme_scheme")
                if not scheme:
                    continue
                first = stage == "first"
                step = sample.trace[0] if first else sample.final_step
                raw = sample.first_raw if first else sample.final_raw
                lines = extract_lines(raw, constraints, step)
                if len(lines) != len(scheme):
                    counts["wrong_length"] += 1
                    continue
                report = (
                    step["rhyme_report"] if step else rhymes.check_rhyme(lines, scheme)
                )
                counts.update(classify_report(lines, report, lexicon))
                counts["matched"] += (
                    len(scheme) - len(set(scheme)) - len(report["failed_pairs"])
                )
            yield config, stage, counts


def print_errors(rows):
    print("\nRhyme failures by pair. Length = stanzas skipped for wrong length.")
    print("Run Stage   Failed  Unresolved    Share   Mismatch    Share  Length")
    total = Counter()
    for config, stage, counts in rows:
        if stage != "first":
            total.update(counts)
        print_counts(config, stage, counts)
    print_counts("All", "final", total)
    print("Unresolved line endings in final/single results (once per line):")
    print(
        ", ".join(
            f"{key}={total[key]}"
            for key in (
                "hyphen_absent",
                "other_absent",
                "ambiguous",
                "unaligned",
                "no_word",
                "local_mismatch",
            )
        )
    )


def print_counts(config, stage, counts):
    unresolved, mismatch = counts["unresolved"], counts["mismatch"]
    failed = unresolved + mismatch

    def share(n):
        return f"{n / failed:.2%}" if failed else "N/A"

    print(
        f"{config:<4}{stage:<7}{failed:>7}{unresolved:>12}{share(unresolved):>9}"
        f"{mismatch:>11}{share(mismatch):>9}{counts['wrong_length']:>8}"
    )


# Manually selected from the committed runs. Formal gains do not imply better lyrics.
CASES = (
    (
        "C2",
        12,
        "Improvement",
        "AABB is satisfied by repeating 'mine'. Both remaining syllable errors are +1.",
    ),
    (
        "C3",
        42,
        "Improvement",
        "Lines 3 and 4 reach seven syllables. "
        "The selected third attempt has a lower penalty than the last.",
    ),
    (
        "C5",
        34,
        "Improvement",
        "Line 3 drops from nine to eight syllables. Both ABAB pairs still fail.",
    ),
    (
        "C4",
        9,
        "Failure",
        "All four attempts repeat the same stanza. "
        "Line 4 stays three syllables above target.",
    ),
    (
        "C3",
        10,
        "Failure",
        "RoLEX cannot resolve 'se-ndoaie' in pair D. "
        "Pair A has two distinct resolved endings.",
    ),
    (
        "C2",
        4,
        "Failure",
        "The prompt asks for around ten syllables. "
        "All lines fit tolerance 1, but rhyme pair B still fails.",
    ),
)


def example_blocks(runs):
    """Render from saved candidate lines, preserving the selected attempt."""
    for config, key, kind, note in CASES:
        if config not in runs:
            continue
        sample = next(s for s in runs[config] if s.golden["id"] == key)
        first, final = sample.trace[0], sample.final_step
        scores = " -> ".join(str(t["violation_score"]) for t in sample.trace)
        parts = [
            f"### {kind} | {config} | ID {key}",
            sample.golden["prompt"],
            f"Penalty by attempt (tol=0): {scores}",
        ]
        for label, step in (("Before", first), ("Selected", final)):
            parts.append(
                f"{label} (iteration {step['iteration']}, "
                f"penalty {step['violation_score']})"
            )
            parts.append("> " + "<br>\n> ".join(step["candidate_lines"]))
        parts.append(note)
        yield "\n\n".join(parts)
