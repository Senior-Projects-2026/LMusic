import csv
from collections import Counter

import pytest
from PIL import Image

from scripts import analyze_experiment3 as exp
from scripts import experiment3_report as report

RESULTS = exp.ROOT / "results"


def read_rows():
    with (RESULTS / "experiment3_summary.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_csv_matches_saved_runs():
    runs = exp.load_experiment()
    agents = {k: v for k, v in runs.items() if v[0].trace}
    rows = read_rows()
    assert len(rows) == 20
    lookup = {(r["config"], r["stage"], int(r["tolerance"])): r for r in rows}
    assert len(lookup) == 20
    for r in exp.metric_rows(agents):
        saved = lookup[r["config"], r["stage"], r["tolerance"]]
        for k, v in r.items():
            if k.endswith(("_pct", "_mae")):
                assert float(saved[k]) == pytest.approx(v, abs=1e-6)
    assert lookup["C0", "single", 0]["clean_format_pct"] == "52.0"
    assert lookup["C1", "single", 0]["clean_format_pct"] == "96.0"


def test_iteration_progress_separates_last_and_selected():
    runs = exp.load_experiment()
    progress = report.progress_rows(runs)
    for row in read_rows():
        if row["stage"] == "final":
            assert row["final_sentiment_pct"] == ""
            assert [float(row[f"strict_attempt_{i}"]) for i in range(1, 5)] == progress[
                row["config"]
            ]
        else:
            assert row["avg_iterations"] == ""
    assert progress["C2"] == [11.30, 10.16, 9.62, 9.44]


def test_markdown_and_pairs():
    final = [r for r in read_rows() if r["stage"] != "first" and r["tolerance"] == "0"]
    counts = [
        sum(int(r[k]) for r in final)
        for k in ("matched_pairs", "unresolved_pairs", "mismatched_pairs")
    ]
    assert counts == [116, 167, 315]
    text = (RESULTS / "experiment3_summary.md").read_text(encoding="utf-8")
    assert "| Unresolved | 167 | 27.93 | 34.65 |" in text
    assert text.count("### Improvement") == text.count("### Failure") == 3
    assert report.pair_stats(Counter())["unresolved_failure_pct"] is None


def test_linked_charts():
    text = (RESULTS / "experiment3_summary.md").read_text(encoding="utf-8")
    for filename in report.FILES:
        assert f"(figures/{filename})" in text
        with Image.open(RESULTS / "figures" / filename) as image:
            assert image.format == "PNG"
            assert image.width == 1600
            assert len(image.getcolors(maxcolors=100000)) > 10
            image.load()
