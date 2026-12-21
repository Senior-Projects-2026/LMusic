import asyncio
import sys
import types

from src.mcp_server import mcp
from src.tools.rhymes import check_rhyme
from src.tools.syllables import count_syllables


def test_mcp_tools_registered():
    tools = asyncio.run(mcp.list_tools())
    tool_names = {tool.name for tool in tools}
    assert {
        "tool_count_syllables",
        "tool_check_rhyme",
        "tool_analyze_sentiment",
        "tool_retrieve_examples",
    }.issubset(tool_names)


def test_syllable_tool_contract():
    lines = ["Pe strada veche plouă iar", "Și vântul bate-n felinar"]
    result = count_syllables(lines=lines, target_syllables=[8, 8])
    assert "passed" in result
    assert "lines" in result
    assert len(result["lines"]) == 2
    assert set(result["lines"][0].keys()) == {
        "line_index",
        "text",
        "actual_syllables",
        "target_syllables",
        "difference",
        "matched",
    }


def test_syllable_tool_respects_tolerance_via_mcp():
    _, strict_payload = asyncio.run(
        mcp.call_tool(
            "tool_count_syllables",
            {
                "lines": ["Pe strada veche plouă iar"],
                "target_syllables": [9],
                "tolerance": 0,
            },
        )
    )
    assert strict_payload["passed"] is False

    _, tolerant_payload = asyncio.run(
        mcp.call_tool(
            "tool_count_syllables",
            {
                "lines": ["Pe strada veche plouă iar"],
                "target_syllables": [9],
                "tolerance": 1,
            },
        )
    )
    assert tolerant_payload["passed"] is True


def test_rhyme_tool_contract():
    lines = [
        "Sub clar de lună stăm tăcuți",
        "De gânduri vechi suntem pierduți",
        "Iar vântul suflă peste mare",
        "Și stinge ultima cărare",
    ]
    result = check_rhyme(lines=lines, scheme="AABB")
    assert result["passed"] is True
    assert result["scheme"] == "AABB"
    assert result["failed_pairs"] == []


def test_rhyme_tool_detects_mismatch():
    lines = [
        "Sub clar de lună stăm tăcuți",
        "Iar vântul suflă peste mare",
    ]
    result = check_rhyme(lines=lines, scheme="AA")
    assert result["passed"] is False
    assert len(result["failed_pairs"]) == 1


def test_mcp_protocol_invocation():
    _, payload = asyncio.run(
        mcp.call_tool(
            "tool_check_rhyme",
            {
                "lines": ["Afară ninge liniștit", "Și visul nostru s-a oprit"],
                "scheme": "AA",
            },
        )
    )
    assert payload["passed"] is True

    _, sentiment_payload = asyncio.run(
        mcp.call_tool(
            "tool_analyze_sentiment",
            {"text": "Ploaie rece în noapte și dor", "target_mood": "melancolic"},
        )
    )
    assert sentiment_payload["advisory"] is True
    assert sentiment_payload["detected_mood"] == "melancolic"


def test_retrieve_examples_tool_contract(monkeypatch):
    fake_examples = [
        {
            "text": "Sub clar de lună stăm tăcuți\nÎn noaptea rece stăm pierduți",
            "author": "Mihai Eminescu",
            "title": "Test",
            "source_url": "https://ro.wikisource.org/wiki/Test",
            "n_lines": 2,
            "rhyme_scheme": "AA",
            "syllables": [8, 8],
            "score": 0.9,
        }
    ]
    captured = {}

    def fake_retrieve_context(
        query,
        strategy="standard",
        chunk_size=None,
        top_k=3,
        n_lines=None,
        rhyme_scheme=None,
        syllables=None,
    ):
        captured.update(
            query=query,
            strategy=strategy,
            chunk_size=chunk_size,
            top_k=top_k,
            n_lines=n_lines,
            rhyme_scheme=rhyme_scheme,
            syllables=syllables,
        )
        return fake_examples

    fake_module = types.ModuleType("src.rag.retriever")
    fake_module.retrieve_context = fake_retrieve_context
    monkeypatch.setitem(sys.modules, "src.rag.retriever", fake_module)

    _, payload = asyncio.run(
        mcp.call_tool(
            "tool_retrieve_examples",
            {
                "query": "dor de casă",
                "n_lines": 4,
                "rhyme_scheme": "ABAB",
                "syllables": 8,
            },
        )
    )

    assert payload == {"examples": fake_examples, "count": 1}
    assert captured == {
        "query": "dor de casă",
        "strategy": "evaluator",
        "chunk_size": 8,
        "top_k": 3,
        "n_lines": 4,
        "rhyme_scheme": "ABAB",
        "syllables": 8,
    }