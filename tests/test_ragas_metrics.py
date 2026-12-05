"""Check the actual pinned RAGAS ID metrics; no judge/network needed."""

import asyncio
import os

import pytest


@pytest.mark.parametrize(
    "metric_name", ["IDBasedContextPrecision", "IDBasedContextRecall"]
)
def test_actual_ragas_id_metric(metric_name):
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    pytest.importorskip("ragas", reason="install requirements-eval.txt")
    from ragas import metrics
    from ragas.dataset_schema import SingleTurnSample

    sample = SingleTurnSample(
        retrieved_context_ids=["a", "b"],
        reference_context_ids=["a", "c"],
    )
    metric = getattr(metrics, metric_name)()
    assert asyncio.run(metric.single_turn_ascore(sample)) == pytest.approx(0.5)
