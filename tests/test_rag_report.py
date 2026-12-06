"""Report coverage and recommendation gating without running models."""

import pytest

from scripts.evaluate_rag import digest, save
from scripts.rag_report import percentile95, report_run


@pytest.fixture
def workspace(tmp_path):
    save(
        tmp_path / "prepared.json",
        {"scope": "development_corpus", "poem_limit": 6, "counts": {}},
    )
    run = tmp_path / "runs/repeat_1"
    save(
        run / "metadata.json",
        {
            "ids": [1, 2],
            "strategies": ["standard"],
            "chunk_sizes": [4],
            "prepared_sha256": digest(tmp_path / "prepared.json"),
        },
    )
    for i, hits in [(1, [{"text": "test"}]), (2, [])]:
        save(
            run / f"cases/{i}_standard_4.json",
            {
                "status": "ok",
                "hits": hits,
                "trace": {"latency_ms": i * 10, "llm_calls": 0},
            },
        )
    folder = run / "scores/test"
    save(
        folder / "metadata.json",
        {
            "capture_metadata_sha256": digest(run / "metadata.json"),
            "references_sha256": None,
            "case_sha256": {p.name: digest(p) for p in (run / "cases").glob("*.json")},
        },
    )
    for i in [1, 2]:
        save(
            folder / f"{i}_standard_4.json",
            {
                "scores": {
                    "context_precision": None,
                    "context_recall": None,
                    "context_relevancy": 1 if i == 1 else None,
                },
                "status": {
                    "context_precision": "references_pending",
                    "context_recall": "references_pending",
                    "context_relevancy": "ok" if i == 1 else "no_contexts",
                },
            },
        )
    return tmp_path


def test_report_shows_coverage_and_never_awards_smoke_winner(workspace):
    report = report_run(workspace, score_name="test")
    row = report["configurations"][0]
    assert row["context_precision"] is None
    assert row["context_precision_n"] == 0
    assert row["context_relevancy"] == 1
    assert row["context_relevancy_n"] == 1
    assert row["relevance_utility"] == 0.5
    assert row["no_context_rate"] == 0.5
    assert row["latency_p50_ms"] == 15
    assert report["recommendation"] is None
    assert report["observed_relevancy_leader"]["strategy"] == "standard"
    assert (workspace / "runs/repeat_1/report/test/comparison.csv").exists()


def test_report_includes_missing_expected_cases(workspace):
    (workspace / "runs/repeat_1/cases/2_standard_4.json").unlink()
    report = report_run(workspace, score_name="test")
    assert report["configurations"][0]["missing"] == 1
    assert report["recommendation"] is None
    assert report["observed_relevancy_leader"] is None


def test_report_rejects_stale_scoring(workspace):
    save(
        workspace / "runs/repeat_1/cases/1_standard_4.json",
        {"status": "ok", "hits": []},
    )
    with pytest.raises(ValueError, match="Stale scores"):
        report_run(workspace, score_name="test")


def test_report_works_without_scores(workspace):
    report = report_run(workspace, score_name="absent")
    assert report["configurations"][0]["unscored"] == 2
    assert report["recommendation_status"] == "not_ready"


def test_ai_reference_report_is_explicit(workspace):
    from scripts.evaluate_rag import read_json

    path = workspace / "runs/repeat_1/scores/test/metadata.json"
    metadata = read_json(path)
    metadata["reference_kind"] = "ai_labeled"
    save(path, metadata)
    result = report_run(workspace, score_name="test")
    assert result["reference_kind"] == "ai_labeled"
    report = (workspace / "runs/repeat_1/report/test/comparison.md").read_text()
    assert "not human-validated gold" in report
    assert "Reference labels: **ai_labeled**" in report


def test_latency_percentile():
    assert percentile95([]) is None
    assert percentile95(list(range(1, 101))) == 95
