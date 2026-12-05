"""Offline checks for retrieval capture, resume and annotation packets."""

from dataclasses import replace

import pytest

from scripts import evaluate_rag as evaluation
from src.rag.config import Settings, chunk_layout
from src.rag.retriever import Retriever
from src.rag.schema import Hit, RetrievalResult, Stanza


@pytest.fixture
def capture_setup(tmp_path, monkeypatch):
    settings = replace(
        Settings(),
        corpus_path=tmp_path / "corpus/stanzas.jsonl",
        bm25_params_path=tmp_path / "corpus/bm25.json",
        qdrant_path=tmp_path / "qdrant",
    )
    config = {
        "inputs_sha256": {},
        "top_k": 3,
        "form_filters": True,
        "strategies": ["standard", "hyde"],
        "chunk_sizes": [2],
    }
    evaluation.save(tmp_path / "prepared.json", {"test": True})
    layout = chunk_layout(settings, 2)
    layout.corpus_path.parent.mkdir(parents=True, exist_ok=True)
    layout.corpus_path.write_text("sample", encoding="utf-8")
    evaluation.save(layout.bm25_params_path, {"test": True})
    evaluation.save(
        tmp_path / "index_2.json",
        {
            **evaluation.embedding_identity(settings, "test-models"),
            "corpus_sha256": evaluation.digest(layout.corpus_path),
            "bm25_sha256": evaluation.digest(layout.bm25_params_path),
        },
    )
    golden = {
        1: {
            "prompt": "test",
            "expected_constraints": {
                "lines": 4,
                "rhyme_scheme": "ABAB",
                "syllables_per_line": 8,
            },
        }
    }
    stanza = Stanza(
        text="vers unu\nvers doi",
        author="Test",
        title="Test",
        poem_id="test",
        stanza_idx=0,
        n_lines=2,
        syllables=[3, 3],
        syll_mean=3,
        rhyme_scheme="AA",
        source_url="test",
    )

    class FakeRetriever:
        calls = []
        closed = 0
        fail = False

        def retrieve(self, query, **kwargs):
            self.calls.append(kwargs)
            if self.fail:
                raise RuntimeError("simulated failure")
            return RetrievalResult(
                kwargs["strategy"], [Hit(stanza, 1)], {"llm_calls": 0}
            )

        def close(self):
            type(self).closed += 1

    monkeypatch.setattr(Retriever, "from_settings", lambda settings: FakeRetriever())
    return config, golden, tmp_path, settings, FakeRetriever


def run_capture(setup):
    config, golden, root, settings, _ = setup
    return evaluation.capture(config, golden, root, settings, [1], "test-models", 1)


def test_capture_resumes_and_preserves_filters(capture_setup):
    assert run_capture(capture_setup) == 0
    _, _, root, _, fake = capture_setup
    assert len(fake.calls) == 2
    assert fake.calls[0]["n_lines"] == 4
    assert fake.calls[0]["chunk_size"] == 2
    assert run_capture(capture_setup) == 0
    assert len(fake.calls) == 2
    assert fake.closed == 2
    row = evaluation.read_json(root / "runs/repeat_1/cases/1_standard_2.json")
    assert row["hits"][0]["poem_id"] == "test"
    assert row["hits"][0]["chunk_id"]


def test_failed_cases_are_retried(capture_setup):
    fake = capture_setup[-1]
    fake.fail = True
    assert run_capture(capture_setup) == 2
    fake.fail = False
    assert run_capture(capture_setup) == 0
    assert len(fake.calls) == 4


def test_resume_rejects_changed_settings(capture_setup):
    run_capture(capture_setup)
    capture_setup[0]["top_k"] = 2
    with pytest.raises(ValueError, match="Resume settings changed"):
        run_capture(capture_setup)


def test_annotation_packet_is_blind_deduplicated_and_not_overwritten(capture_setup):
    run_capture(capture_setup)
    root = capture_setup[2]
    packet = evaluation.export_candidates(root, 1)
    rows = evaluation.read_json(packet)["candidates"]
    assert len(rows) == 1
    assert "strategy" not in rows[0] and "rank" not in rows[0]
    assert rows[0]["relevant"] is None
    with pytest.raises(ValueError, match="exists"):
        evaluation.export_candidates(root, 1)
