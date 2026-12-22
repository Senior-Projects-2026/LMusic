import pytest

from scripts import analyze_experiment3 as exp
from scripts import experiment3_metrics as metrics
from scripts.experiment3_metrics import clean_format, score_stanza, summarize


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Iată strofa\nLuna",
        "Refren:\nLuna",
        "Luna\nSpune-mi dacă vrei",
        "1) Luna",
        "• Luna",
        "# Luna",
        "**Luna**",
        "Luna\nCerul\nStele",
    ],
)
def test_raw_format_problems(text):
    assert not clean_format(text, 2 if text.endswith("Stele") else None)


def test_single_output_uses_agent_cap_but_checks_original_format():
    score = score_stanza("Luna\nCerul\nStele", {"lines": 2})
    assert score.passed(0)
    assert not score.clean
    assert clean_format("Luna\n\nCerul", 2)


def test_tolerance_rescores_signed_differences_not_saved_verdict():
    step = {
        "candidate_lines": ["a", "b", "c"],
        "syllable_report": {
            "passed": False,
            "lines": [{"difference": n} for n in (-1, 0, 1)],
        },
    }
    score = score_stanza("a\nb\nc", {"syllables_per_line": 8}, step)
    strict = summarize([score], 0)
    relaxed = summarize([score], 1)
    assert strict["syllable_line_pct"] == pytest.approx(100 / 3)
    assert strict["syllable_stanza_pct"] == strict["full_pass_pct"] == 0
    assert relaxed["syllable_stanza_pct"] == relaxed["full_pass_pct"] == 100
    assert strict["syllable_mae"] == relaxed["syllable_mae"] == 2 / 3


def test_no_targets_do_not_inflate_component_rates():
    free = score_stanza("Luna", {}, {"candidate_lines": ["Luna"]})
    row = summarize([free], 0)
    assert row["full_pass_pct"] == 100
    assert row.pop("clean_format_pct") == 100
    assert row.pop("full_pass_pct") == 100
    assert all(v is None for v in row.values())


def test_missing_line_fails_stanza_and_excludes_unscored_pairs():
    step = {
        "candidate_lines": ["a"],
        "syllable_report": {"lines": [{"difference": 0}]},
        "rhyme_report": None,
    }
    score = score_stanza("a", {"syllables_per_line": 8, "rhyme_scheme": "AA"}, step)
    row = summarize([score], 1)
    assert row["line_count_accuracy_pct"] == row["full_pass_pct"] == 0
    assert row["syllable_line_pct"] == 100
    assert row["syllable_stanza_pct"] == row["rhyme_stanza_pct"] == 0
    assert row["rhyme_pair_pct"] is None


def test_rhyme_pairs_use_label_anchors():
    step = {
        "candidate_lines": list("abcd"),
        "rhyme_report": {
            "passed": False,
            "failed_pairs": [{"expected_line": 0, "actual_line": 2}],
        },
    }
    score = score_stanza("a\nb\nc\nd", {"rhyme_scheme": "AAAA"}, step)
    assert summarize([score], 0)["rhyme_pair_pct"] == pytest.approx(200 / 3)
    assert not score.passed(1)


def test_missing_rolex_is_not_a_rhyme_failure(monkeypatch):
    monkeypatch.setattr(metrics, "check_rhyme", lambda *_: {"error": "RoLEX missing"})
    with pytest.raises(ValueError, match="RoLEX missing"):
        score_stanza("Luna\nBuna", {"rhyme_scheme": "AA"})


def test_agent_scores_match_saved_summaries_and_individual_verdicts():
    runs = {
        k: v for k, v in exp.load_experiment().items() if k in ("C2", "C3", "C4", "C5")
    }
    rows = list(exp.metric_rows(runs))
    assert len(rows) == 16
    for row in rows:
        if row["tolerance"] == 0:
            summary = exp.read_json(exp.ROOT / "results" / exp.FILES[row["config"]])[
                "summary"
            ]
            field = (
                "first_pass_pct" if row["stage"] == "first" else "post_react_pass_pct"
            )
            assert row["full_pass_pct"] == summary[field]
    for samples in runs.values():
        for sample in samples:
            for step in sample.trace:
                score = score_stanza(
                    step["raw_generation"], sample.golden["expected_constraints"], step
                )
                assert score.passed(0) == step["passed"]
                assert not score.passed(0) or score.passed(1)


def test_clean_format_matches_finetune_notebook():
    runs = exp.load_experiment()
    for config, expected in (("C0", 26), ("C1", 48)):
        assert (
            sum(
                clean_format(s.first_raw, s.golden["expected_constraints"].get("lines"))
                for s in runs[config]
            )
            == expected
        )
