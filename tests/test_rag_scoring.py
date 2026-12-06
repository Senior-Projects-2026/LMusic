"""Scoring policy tests: no model calls or downloaded lexical resources."""

import asyncio

import pytest

from scripts import rag_scoring
from scripts.evaluate_rag import save
from scripts.rag_scoring import reviewed_references, score_case


def record(hits=None, status="ok"):
    return {
        "golden_id": 1,
        "strategy": "standard",
        "chunk_size": 4,
        "status": status,
        "query": "versuri despre mare",
        "hits": [
            {"poem_id": p, "text": p}
            for p in (hits if hits is not None else ["a", "b"])
        ],
    }


class Metrics:
    def __init__(self, value=0.5):
        self.calls = []
        self.value = value

    async def score(self, name, payload):
        self.calls.append((name, payload))
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def test_missing_references_do_not_invent_precision_recall():
    metrics = Metrics()
    result = asyncio.run(score_case(record(), {}, metrics))
    assert result["scores"] == {
        "context_precision": None,
        "context_recall": None,
        "context_relevancy": 0.5,
    }
    assert result["status"]["context_precision"] == "references_pending"
    assert len(metrics.calls) == 1


def test_unjudged_is_not_treated_as_negative():
    result = asyncio.run(score_case(record(), {1: {"a": True}}, Metrics()))
    assert result["unjudged_poem_ids"] == ["b"]
    assert result["status"]["context_recall"] == "unjudged_retrievals"
    assert result["scores"]["context_recall"] is None


def test_reviewed_reference_inputs_and_rank_deduplication():
    metrics = Metrics()
    result = asyncio.run(
        score_case(
            record(["b", "a", "a"]),
            {1: {"a": True, "b": False, "c": True}},
            metrics,
        )
    )
    assert set(result["status"].values()) == {"ok"}
    assert metrics.calls[0][1] == {
        "retrieved_context_ids": ["b", "a"],
        "reference_context_ids": ["a", "c"],
    }
    assert metrics.calls[2][1]["retrieved_contexts"] == ["b", "a", "a"]


def test_empty_retrieval_only_recall_can_score_with_positive_references():
    result = asyncio.run(score_case(record([]), {1: {"a": True}}, Metrics(0)))
    assert result["scores"]["context_recall"] == 0
    assert result["scores"]["context_precision"] is None
    assert result["status"]["context_relevancy"] == "no_contexts"


def test_failed_retrieval_is_not_a_zero_score():
    metrics = Metrics()
    result = asyncio.run(score_case(record(status="error"), {}, metrics))
    assert not metrics.calls
    assert all(value is None for value in result["scores"].values())
    assert set(result["status"].values()) == {"retrieval_error"}


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), -1, 2, RuntimeError("timeout")]
)
def test_bad_metric_values_are_reported(value):
    result = asyncio.run(score_case(record(), {}, Metrics(value)))
    assert result["status"]["context_relevancy"] == "metric_error"
    assert result["scores"]["context_relevancy"] is None


def test_no_positive_references_are_undefined():
    result = asyncio.run(
        score_case(record(), {1: {"a": False, "b": False}}, Metrics(0))
    )
    assert result["status"]["context_recall"] == "no_positive_references"
    assert result["scores"]["context_recall"] is None
    assert result["scores"]["context_precision"] == 0


def packet_row(**changes):
    return {
        "golden_id": 1,
        "poem_id": "a",
        "relevant": True,
        "reviewer": "Test reviewer",
        "rationale": "Test rationale",
        **changes,
    }


@pytest.mark.parametrize(
    "row",
    [
        packet_row(relevant=None),
        packet_row(relevant=1),
        packet_row(reviewer=""),
        packet_row(rationale=""),
    ],
)
def test_review_requires_explicit_human_fields(tmp_path, row):
    path = tmp_path / "references.json"
    save(path, {"status": "reviewed", "candidates": [row]})
    with pytest.raises(ValueError):
        reviewed_references(path)


def test_pending_and_duplicate_annotations_rejected(tmp_path):
    path = tmp_path / "references.json"
    save(path, {"status": "unreviewed", "candidates": []})
    with pytest.raises(ValueError, match="status=reviewed"):
        reviewed_references(path)
    save(path, {"status": "reviewed", "candidates": [packet_row(), packet_row()]})
    with pytest.raises(ValueError, match="Duplicate"):
        reviewed_references(path)


def test_reference_packet_loads_without_model(tmp_path):
    path = tmp_path / "references.json"
    save(path, {"status": "reviewed", "candidates": [packet_row()]})
    assert reviewed_references(path) == {1: {"a": True}}
    assert reviewed_references(None) == {}


@pytest.mark.parametrize("reviewer", ["AI", "AI: test"])
def test_ai_reference_opt_in_preserves_provenance(tmp_path, reviewer):
    path = tmp_path / "ai.json"
    packet = {
        "status": "ai_labeled",
        "human_validated": False,
        "annotation_metadata": {"model_tag": "test"},
        "candidates": [packet_row(reviewer=reviewer)],
    }
    save(path, packet)
    with pytest.raises(ValueError, match="allow-ai-references"):
        reviewed_references(path)
    assert reviewed_references(path, allow_ai=True) == {1: {"a": True}}
    packet["candidates"][0]["reviewer"] = "Person"
    save(path, packet)
    with pytest.raises(ValueError, match="identify reviewer as AI"):
        reviewed_references(path, allow_ai=True)


def test_reuse_relevance_only_computes_id_metrics():
    metrics = Metrics()
    result = asyncio.run(
        score_case(record(), {1: {"a": True, "b": False}}, metrics, ("ok", 0.8))
    )
    assert result["scores"]["context_relevancy"] == 0.8
    assert [name for name, _ in metrics.calls] == [
        "context_precision",
        "context_recall",
    ]
    with pytest.raises(ValueError, match="Invalid cached relevance"):
        asyncio.run(score_case(record(), {}, metrics, ("ok", float("nan"))))


@pytest.fixture
def score_workspace(tmp_path, monkeypatch):
    run = tmp_path / "runs/repeat_1"
    save(run / "metadata.json", {"test": True})
    save(run / "cases/1_standard_4.json", record())
    metric = Metrics()
    monkeypatch.setattr(rag_scoring, "version", lambda _: "0.3.8")
    monkeypatch.setattr(rag_scoring, "RagasMetrics", lambda _: metric)
    return tmp_path, metric


def test_score_resume_and_changed_inputs(score_workspace):
    root, metric = score_workspace
    config = {"judge": {"model": "test", "base_url": "test"}}
    assert rag_scoring.score_run(config, root, 1, None, "test", "default") == 0
    assert rag_scoring.score_run(config, root, 1, None, "test", "default") == 0
    assert len(metric.calls) == 1
    save(root / "runs/repeat_1/cases/1_standard_4.json", record(["c"]))
    with pytest.raises(ValueError, match="inputs changed"):
        rag_scoring.score_run(config, root, 1, None, "test", "default")


def test_score_metric_errors_are_retried(score_workspace):
    root, metric = score_workspace
    config = {"judge": {}}
    metric.value = RuntimeError("network unavailable")
    assert rag_scoring.score_run(config, root, 1, None, "test", "default") == 1
    metric.value = 0.5
    assert rag_scoring.score_run(config, root, 1, None, "test", "default") == 0
    assert len(metric.calls) == 2


def test_reuse_requires_unchanged_cases_and_judge(score_workspace):
    root, metric = score_workspace
    config = {"judge": {"model": "test"}}
    rag_scoring.score_run(config, root, 1, None, "test", "first")
    rag_scoring.score_run(
        config, root, 1, None, "test", "second", reuse_relevancy="first"
    )
    assert len(metric.calls) == 1
    with pytest.raises(ValueError, match="judge/version mismatch"):
        rag_scoring.score_run(
            {"judge": {}}, root, 1, None, "test", "bad", reuse_relevancy="first"
        )
    save(root / "runs/repeat_1/cases/1_standard_4.json", record(["changed"]))
    with pytest.raises(ValueError, match="case changed"):
        rag_scoring.score_run(
            config, root, 1, None, "test", "changed", reuse_relevancy="first"
        )


def test_score_name_cannot_escape_workspace(score_workspace):
    with pytest.raises(ValueError, match="score-name"):
        rag_scoring.score_run({}, score_workspace[0], 1, None, "test", "../escape")
