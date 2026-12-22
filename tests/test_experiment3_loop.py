"""ReAct metrics and consistency checks against the recorded runs."""

from scripts import analyze_experiment3 as exp
from scripts.experiment3_metrics import sentiment_alignment, violation_score


def test_tolerance_waives_only_small_errors():
    step = {
        "violation_score": 8,
        "syllable_report": {"lines": [{"difference": d} for d in (-1, 1, 0, 2, -2)]},
    }
    assert violation_score(step, 0) == 8
    assert violation_score(step, 1) == 6
    assert violation_score({"violation_score": 3}, 1) == 3


def test_sentiment_requires_target_and_boolean_label():
    steps = [
        {},
        {"sentiment_report": {"aligned": True, "target_mood": None}},
        {"sentiment_report": {"target_mood": "calm"}},
    ]
    assert sentiment_alignment(steps) == (None, 0)
    steps.extend(
        {"sentiment_report": {"aligned": aligned, "target_mood": "calm"}}
        for aligned in (False, True)
    )
    assert sentiment_alignment(steps) == (50, 2)


def test_repeat_recovery_and_selected_step():
    def step(score, repeat=False):
        return {"violation_score": score, "repeated_previous": repeat, "passed": False}

    trace = [step(7), step(7, True), step(2), step(6)]
    sample = exp.Sample({}, "", "", trace, trace[2])
    rates = [
        {"config": "C2", "stage": stage, "tolerance": tol, "full_pass_pct": 0}
        for stage in ("first", "final")
        for tol in (0, 1)
    ]
    result = next(exp.loop_rows({"C2": [sample]}, rates))
    assert result["repeat_pct"] == 100
    assert result["stuck_pct"] == 0
    assert result["first_violation_score"] == 7
    assert result["final_violation_score"] == 2
    assert result["improved_pct"] == 100


def test_all_agent_runs():
    runs = exp.load_experiment()
    agents = {k: v for k, v in runs.items() if k in ("C2", "C3", "C4", "C5")}
    rows = list(exp.loop_rows(runs, list(exp.metric_rows(agents))))
    assert len(rows) == 8
    for row in rows:
        config = row["config"]
        summary = exp.read_json(exp.ROOT / "results" / exp.FILES[config])["summary"]
        assert row["avg_iterations"] == summary["avg_iterations"]
        assert row["first_sentiment_pct"] is row["final_sentiment_pct"] is None
        assert 0 <= row["stuck_pct"] <= row["repeat_pct"] <= 100
        if row["tolerance"] == 0:
            assert row["pass_gain_pp"] == (
                summary["post_react_pass_pct"] - summary["first_pass_pct"]
            )
        else:
            assert row["pass_gain_pp"] == {"C2": 4, "C3": 0, "C4": 0, "C5": 2}[config]


def test_recorded_repetition_flags():
    for samples in exp.load_experiment().values():
        for sample in samples:
            previous = []
            for step in sample.trace:
                lines = [line.strip().lower() for line in step["candidate_lines"]]
                assert step["repeated_previous"] == (bool(lines) and lines == previous)
                previous = lines
