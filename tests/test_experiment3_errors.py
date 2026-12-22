from collections import Counter

import pytest

from scripts import analyze_experiment3 as exp
from scripts import experiment3_errors as errors


def test_unresolved_pair_counted_once_and_anchor_not_duplicated():
    report = {
        "endings": ["", "", "a", "e"],
        "failed_pairs": [
            {"expected_line": i, "actual_line": j} for i, j in [(0, 1), (0, 2), (2, 3)]
        ],
    }
    lines = ["se-ndoaie,", "haine!", "da", "ce"]
    counts = errors.classify_report(lines, report, {"haine": {"a", "i"}})
    assert counts == Counter(unresolved=2, mismatch=1, hyphen_absent=1, ambiguous=1)


@pytest.mark.parametrize(
    "line,reason",
    [
        ("Luna...", "other_absent"),
        ("123!", "no_word"),
        ("În CER", "unaligned"),
        ("Dor", "local_mismatch"),
    ],
)
def test_local_lexicon_classification(line, reason):
    assert errors.ending_reason(line, {"cer": {"", "e r"}, "dor": {"o r"}}) == reason


def test_setup_error_is_not_an_unresolved_pair():
    with pytest.raises(ValueError, match="RoLEX"):
        errors.classify_report([], {"error": "RoLEX missing"}, {})


def test_failed_pairs_match_existing_scores(monkeypatch):
    # Saved agent reports suffice for pair counts without a local dictionary.
    monkeypatch.setattr(errors.rhymes, "_load_lexicon", lambda _: {})
    runs = {k: v for k, v in exp.load_experiment().items() if v[0].trace}
    rows = list(errors.error_rows(runs))
    assert len(rows) == 8
    for config, stage, counts in rows:
        steps = [s.trace[0] if stage == "first" else s.final_step for s in runs[config]]
        reports = [t["rhyme_report"] for t in steps if t["rhyme_report"]]
        pairs = [p for r in reports for p in r["failed_pairs"]]
        assert counts["unresolved"] + counts["mismatch"] == len(pairs)
        assert counts["unresolved"] == sum(
            not (p["expected_ending"] and p["actual_ending"]) for p in pairs
        )
        expected = sum(
            "rhyme_scheme" in s.golden["expected_constraints"] for s in runs[config]
        )
        assert len(reports) + counts["wrong_length"] == expected


def test_examples_match_saved_runs():
    runs = exp.load_experiment()
    blocks = list(errors.example_blocks(runs))
    assert len(blocks) == 6
    assert sum(b.startswith("### Improvement") for b in blocks) == 3
    for (config, key, kind, _), block in zip(errors.CASES, blocks):
        sample = next(s for s in runs[config] if s.golden["id"] == key)
        if kind == "Improvement":
            assert (
                sample.final_step["violation_score"]
                < sample.trace[0]["violation_score"]
            )
        else:
            assert not sample.final_step["passed"]
        assert sample.golden["prompt"] in block
        assert all(
            line in block
            for step in (sample.trace[0], sample.final_step)
            for line in step["candidate_lines"]
        )
    assert "Selected (iteration 3, penalty 6)" in blocks[1]
    assert list(errors.example_blocks({"C0": runs["C0"]})) == []
