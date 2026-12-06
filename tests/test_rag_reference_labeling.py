"""AI annotation provenance, strict responses and resumable persistence."""

import json
from types import SimpleNamespace

import pytest

from scripts import label_rag_references as labeling
from scripts.evaluate_rag import read_json, save


def test_missing_answers_are_split_not_defaulted(monkeypatch):
    calls = []

    def chat(llm, messages, schema, **kwargs):
        rows = json.loads(messages[1]["content"])
        calls.append(len(rows))
        return {"labels": [{"id": 0, "relevant": False, "rationale": "Alta tema."}]}

    monkeypatch.setattr("src.rag.llm.chat_json", chat)
    batch = [{"query": "mare", "texts": ["munte"]}] * 2
    labels = labeling.label_batch(None, batch)
    assert calls == [2, 1, 1]
    assert [row["relevant"] for row in labels] == [False, False]


def test_resume_preserves_original_and_ai_provenance(tmp_path, monkeypatch):
    source, output = tmp_path / "input.json", tmp_path / "ai.json"
    save(
        source, {"candidates": [{"query": "mare", "texts": [str(i)]} for i in range(3)]}
    )
    original_bytes = source.read_bytes()
    calls = []

    def fail_second(llm, batch):
        calls.append(batch)
        if len(calls) == 2:
            raise RuntimeError("Connection stopped")
        return [{"relevant": True, "rationale": "Imagine marina."}]

    monkeypatch.setattr(labeling, "label_batch", fail_second)
    llm = SimpleNamespace(model="test-model")
    with pytest.raises(RuntimeError):
        labeling.label_packet(source, output, llm, "test", 1)
    assert read_json(output)["completed"] == 1
    monkeypatch.setattr(
        labeling,
        "label_batch",
        lambda llm, batch: [
            {"relevant": False, "rationale": "Nu exprima tema."} for _ in batch
        ],
    )
    result = labeling.label_packet(source, output, llm, "test", 1)
    assert result["status"] == "ai_labeled"
    assert result["human_validated"] is False
    assert result["completed"] == 3
    assert result["candidates"][0]["relevant"] is True
    assert all(row["reviewer"] == "AI" for row in result["candidates"])
    assert source.read_bytes() == original_bytes
    with pytest.raises(ValueError, match="settings changed"):
        labeling.label_packet(source, output, llm, "another-model", 1)


@pytest.mark.parametrize(
    "labels",
    [
        [{"id": 0, "relevant": "true", "rationale": "text"}],
        [{"id": 0, "relevant": True, "rationale": " "}],
        [{"id": 1, "relevant": True, "rationale": "text"}],
    ],
)
def test_invalid_labels_are_rejected(labels):
    with pytest.raises(ValueError):
        labeling.validate_labels({"labels": labels}, 1)
