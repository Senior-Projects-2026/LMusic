"""Input validation for the committed Experiment 3 artifacts."""

import pytest

from scripts import analyze_experiment3 as exp


def test_full_experiment():
    runs = exp.load_experiment()
    assert list(runs) == ["C0", "C1", "C2", "C3", "C4", "C5"]
    for samples in runs.values():
        assert sorted(s.golden["id"] for s in samples) == list(range(1, 51))
    for config in ("C0", "C1"):
        assert all(not s.trace and s.first_raw == s.final_raw for s in runs[config])
    earlier = next(s for s in runs["C2"] if s.final_step != s.trace[-1])
    assert earlier.final_raw == earlier.final_step["raw_generation"]
    assert earlier.first_raw == earlier.trace[0]["raw_generation"]
    assert any(not s.golden["expected_constraints"] for s in runs["C3"])


def test_select_only_llama_by_id():
    data = exp.read_json(exp.ROOT / "results" / exp.FILES["C0"])
    data["outputs"].reverse()
    rows = exp.load_rows("C0", data)
    assert rows[1]["id"] == 1
    assert {r["model"] for r in rows.values()} == {"llama-3.2-3b"}


@pytest.mark.parametrize("bad_id", [1, 51, "50"])
def test_invalid_or_duplicate_id(bad_id):
    rows = [{"id": i} for i in range(1, 50)] + [{"id": bad_id}]
    with pytest.raises(ValueError, match="ID"):
        exp.by_id(rows)


@pytest.mark.parametrize(
    "section,field,value,error",
    [
        ("summary", "temperature", 0.4, "temperature"),
        ("summary", "adapter_path", "unexpected", "adapter_path"),
        ("summary", "rag_chunk_size", 4, "rag_chunk_size"),
        ("row", "prompt", "wrong", "C3 ID 1: prompt"),
        ("row", "constraints", {}, "constraints"),
        ("row", "retrieved_examples", [], "RAG context"),
        ("row", "trace", [], "trace"),
        ("row", "lines", ["wrong"], "returned lines"),
        ("step", "iteration", 2, "iteration"),
        ("step", "rhyme_report", None, "rhyme endings"),
        ("step", "syllable_report", None, "syllable_report"),
    ],
)
def test_reject_incompatible_run(monkeypatch, section, field, value, error):
    original = exp.read_json

    def altered(path):
        data = original(path)
        if path.name == "exp3_base_rag.json":
            row = data["results"][0]
            target = {"summary": data["summary"], "row": row, "step": row["trace"][0]}
            target[section][field] = value
        return data

    monkeypatch.setattr(exp, "read_json", altered)
    with pytest.raises(ValueError, match=error):
        exp.load_experiment(allow_partial=True)


def test_missing_run_requires_explicit_partial_mode(monkeypatch):
    monkeypatch.setitem(exp.FILES, "C3", "absent.json")
    with pytest.raises(FileNotFoundError):
        exp.load_experiment()
    assert set(exp.load_experiment(allow_partial=True)) == {
        "C0",
        "C1",
        "C2",
        "C4",
        "C5",
    }
