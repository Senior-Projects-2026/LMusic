"""Score fixed Experiment 3 outputs. Tolerance never changes the chosen iteration."""

import re
import unicodedata
from dataclasses import dataclass
from statistics import mean

from src.tools.rhymes import check_rhyme
from src.tools.syllables import count_syllables


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", plain).split())


def clean_format(text: str, expected_lines: int | None) -> bool:
    """Mirror output_format_problems in notebooks/finetune_qlora.ipynb."""
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if not lines or (expected_lines and len(lines) != expected_lines):
        return False
    first = _normalize(lines[0]).split()
    last = _normalize(lines[-1])
    intros = {
        "iata",
        "sigur",
        "desigur",
        "bineinteles",
        "poftim",
        "ok",
        "okay",
        "here",
        "sure",
        "certainly",
    }
    outros = (
        "daca vrei",
        "sper ca",
        "spune mi",
        "te pot ajuta",
        "let me know",
        "i hope",
    )
    return not (
        (first and first[0] in intros)
        or lines[0].rstrip().endswith(":")
        or any(phrase in last for phrase in outros)
        or "**" in text
        or "```" in text
        or text.lstrip().startswith("#")
        or any(re.match(r"^\s*(\d+[.)]|[-*•])\s", line) for line in lines)
    )


@dataclass
class Stanza:
    line_ok: bool | None
    errors: list[int] | None
    rhyme_ok: bool | None
    pairs: int
    failed_pairs: int
    clean: bool

    def syllables_ok(self, tolerance: int) -> bool | None:
        if self.errors is None:
            return None
        return (
            bool(self.errors)
            and self.line_ok is not False
            and max(self.errors) <= tolerance
        )

    def passed(self, tolerance: int) -> bool:
        # Match the agent: an unspecified constraint cannot cause failure.
        return False not in (self.line_ok, self.syllables_ok(tolerance), self.rhyme_ok)


def extract_lines(raw: str, constraints: dict, step: dict | None):
    if step is not None:
        return step["candidate_lines"]
    from src.agent.react_agent import clean_lyric_lines

    n = constraints.get("lines") or len(constraints.get("rhyme_scheme", "")) or None
    return clean_lyric_lines(raw, max_lines=n)


def score_stanza(raw: str, constraints: dict, step: dict | None = None) -> Stanza:
    scheme = constraints.get("rhyme_scheme", "")
    target = constraints.get("syllables_per_line")
    n = constraints.get("lines") or len(scheme) or None
    lines = extract_lines(raw, constraints, step)

    errors = None
    if target is not None:
        report = step["syllable_report"] if step else count_syllables(lines, [target])
        errors = [abs(item["difference"]) for item in report["lines"]] if lines else []

    rhyme_ok = None
    pairs = failed = 0
    if scheme:
        # A length mismatch fails stanza rhyme but supplies no phonetic pairs.
        rhyme_ok = False
        if len(lines) == len(scheme):
            report = step["rhyme_report"] if step else check_rhyme(lines, scheme)
            if report.get("error"):
                raise ValueError(report["error"])
            rhyme_ok = report["passed"]
            # check_rhyme compares each later occurrence to its label's anchor.
            pairs = len(scheme) - len(set(scheme))
            failed = len(report["failed_pairs"])

    return Stanza(
        len(lines) == n if n else None,
        errors,
        rhyme_ok,
        pairs,
        failed,
        clean_format(raw, constraints.get("lines")),
    )


def percent(values):
    applicable = [value for value in values if value is not None]
    return 100 * sum(applicable) / len(applicable) if applicable else None


def violation_score(step: dict, tolerance: int) -> int:
    """Re-score a saved tol=0 step without changing the agent's selection."""
    report = step.get("syllable_report") or {}
    # The agent adds the full absolute error only for out-of-tolerance lines.
    waived = sum(
        abs(line["difference"])
        for line in report.get("lines", [])
        if abs(line["difference"]) <= tolerance
    )
    return step["violation_score"] - waived


def sentiment_alignment(steps):
    """Without a target, the tool's default aligned=True is uninformative."""
    labels = []
    for step in steps:
        report = step.get("sentiment_report") or {}
        if (report.get("target_mood") or "").strip() and isinstance(
            report.get("aligned"), bool
        ):
            labels.append(report["aligned"])
    return percent(labels), len(labels)


def summarize(stanzas: list[Stanza], tolerance: int) -> dict:
    """Pool lines/pairs across prompts. Skip missing targets, not failures."""
    errors = [e for s in stanzas for e in (s.errors or [])]
    pairs = sum(s.pairs for s in stanzas)
    failed = sum(s.failed_pairs for s in stanzas)
    constrained = [s for s in stanzas if s.line_ok is not None or s.errors is not None]
    return {
        "full_pass_pct": percent(s.passed(tolerance) for s in stanzas),
        "constrained_pass_pct": percent(s.passed(tolerance) for s in constrained),
        "line_count_accuracy_pct": percent(s.line_ok for s in stanzas),
        "syllable_line_pct": percent(e <= tolerance for e in errors),
        "syllable_stanza_pct": percent(s.syllables_ok(tolerance) for s in stanzas),
        "syllable_mae": mean(errors) if errors else None,
        "rhyme_pair_pct": 100 * (pairs - failed) / pairs if pairs else None,
        "rhyme_stanza_pct": percent(s.rhyme_ok for s in stanzas),
        "clean_format_pct": percent(s.clean for s in stanzas),
    }
