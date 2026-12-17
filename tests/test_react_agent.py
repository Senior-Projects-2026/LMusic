"""Unit and integration tests for the ReAct lyric-generation agent."""

from __future__ import annotations

import sys
import types

from src.agent.react_agent import AgentConfig, ReActLyricAgent, clean_lyric_lines

VALID_STANZA = "Sub clar de lună stăm tăcuți\nÎn noaptea rece stăm pierduți"


def test_clean_lyric_lines_strips_chatter_and_numbering():
    raw = """Bună! Iată strofa cerută:
1. Pe strada veche plouă iar
2. Și vântul bate-n felinar
Sper că îți place această strofă!"""
    assert clean_lyric_lines(raw, max_lines=2) == [
        "Pe strada veche plouă iar",
        "Și vântul bate-n felinar",
    ]


def test_react_agent_passes_on_first_iteration():
    def mock_slm(messages):
        return VALID_STANZA

    agent = ReActLyricAgent(
        config=AgentConfig(max_iterations=3, use_rag=False),
        generator_fn=mock_slm,
    )
    result = agent.generate(
        prompt="Scrie 2 versuri despre noapte",
        constraints={"lines": 2, "syllables_per_line": 8, "rhyme_scheme": "AA"},
    )

    assert result.passed is True
    assert result.iterations_used == 1
    assert result.lines == [
        "Sub clar de lună stăm tăcuți",
        "În noaptea rece stăm pierduți",
    ]
    assert result.trace[0].syllables_ok is True
    assert result.trace[0].rhyme_ok is True


def test_react_agent_self_corrects_using_mcp_observation():
    calls = []

    def mock_slm(messages):
        calls.append(messages)
        if len(calls) == 1:
            return "Pe strada veche plouă foarte iar\nȘi vântul bate-n noapte"
        return VALID_STANZA

    agent = ReActLyricAgent(
        config=AgentConfig(max_iterations=4, use_rag=False),
        generator_fn=mock_slm,
    )
    result = agent.generate(
        prompt="Scrie 2 versuri despre noapte",
        constraints={"lines": 2, "syllables_per_line": 8, "rhyme_scheme": "AA"},
    )

    assert result.passed is True
    assert result.iterations_used == 2
    assert len(calls) == 2

    feedback_prompt = calls[1][-1]["content"]
    assert "silabe" in feedback_prompt
    assert "rimă" in feedback_prompt or "rimează" in feedback_prompt


def test_react_agent_returns_best_candidate_on_max_iterations():
    attempts = [
        "Un singur vers scurt",
        "Pe strada veche plouă iar\nSub clar de lună stăm tăcuți",
        "Azi\nIeri",
    ]
    idx = {"i": 0}

    def mock_slm(messages):
        out = attempts[idx["i"]]
        idx["i"] += 1
        return out

    agent = ReActLyricAgent(
        config=AgentConfig(max_iterations=3, use_rag=False),
        generator_fn=mock_slm,
    )
    result = agent.generate(
        prompt="Scrie 2 versuri",
        constraints={"lines": 2, "syllables_per_line": 8, "rhyme_scheme": "AA"},
    )

    assert result.passed is False
    assert result.iterations_used == 3
    assert result.lines == [
        "Pe strada veche plouă iar",
        "Sub clar de lună stăm tăcuți",
    ]


def test_react_agent_injects_rag_examples_into_prompt():
    captured_messages = []

    def mock_retriever(query, strategy="standard", chunk_size=4, top_k=3):
        assert strategy == "hyde"
        assert chunk_size == 4
        assert top_k == 2
        return [{"text": "Sub cerul plin de stele reci\nPrin gânduri liniștite treci"}]

    def mock_slm(messages):
        captured_messages.extend(messages)
        return VALID_STANZA

    agent = ReActLyricAgent(
        config=AgentConfig(
            use_rag=True,
            rag_strategy="hyde",
            rag_chunk_size=4,
            rag_top_k=2,
        ),
        generator_fn=mock_slm,
        retriever_fn=mock_retriever,
    )
    result = agent.generate(
        prompt="Scrie 2 versuri",
        constraints={"lines": 2, "syllables_per_line": 8, "rhyme_scheme": "AA"},
    )

    assert result.passed is True
    assert len(result.retrieved_examples) == 1
    assert "Sub cerul plin de stele reci" in captured_messages[1]["content"]


def test_react_agent_forwards_form_filters_and_uses_exp2_defaults():
    cfg = AgentConfig()
    assert cfg.rag_strategy == "evaluator"
    assert cfg.rag_chunk_size == 8

    received = {}

    def mock_retriever(
        query,
        strategy="standard",
        chunk_size=None,
        top_k=3,
        n_lines=None,
        rhyme_scheme=None,
        syllables=None,
    ):
        received.update(
            query=query,
            strategy=strategy,
            chunk_size=chunk_size,
            top_k=top_k,
            n_lines=n_lines,
            rhyme_scheme=rhyme_scheme,
            syllables=syllables,
        )
        return [
            {
                "text": "Sub cerul plin de stele reci\nPrin gânduri liniștite treci",
                "author": "Mihai Eminescu",
                "title": "Test",
            }
        ]

    agent = ReActLyricAgent(
        config=cfg,
        generator_fn=lambda _: VALID_STANZA,
        retriever_fn=mock_retriever,
    )
    agent.generate(
        prompt="Scrie 2 versuri",
        constraints={"lines": 2, "syllables_per_line": 8, "rhyme_scheme": "AA"},
    )

    assert received == {
        "query": "Scrie 2 versuri",
        "strategy": "evaluator",
        "chunk_size": 8,
        "top_k": 3,
        "n_lines": 2,
        "rhyme_scheme": "AA",
        "syllables": 8,
    }


def test_react_agent_routes_default_retrieval_through_mcp(monkeypatch):
    fake_examples = [
        {
            "text": "Sub cerul plin de stele reci\nPrin gânduri liniștite treci",
            "author": "Mihai Eminescu",
            "title": "MCP Test",
        }
    ]
    captured_args = {}

    def fake_retrieve_context(
        query,
        strategy="standard",
        chunk_size=None,
        top_k=3,
        n_lines=None,
        rhyme_scheme=None,
        syllables=None,
    ):
        captured_args.update(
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

    captured_messages = []

    def mock_slm(messages):
        captured_messages.extend(messages)
        return VALID_STANZA

    agent = ReActLyricAgent(
        config=AgentConfig(use_rag=True, use_mcp_protocol=True),
        generator_fn=mock_slm,
    )
    result = agent.generate(
        prompt="Scrie 2 versuri despre noapte",
        constraints={"lines": 2, "syllables_per_line": 8, "rhyme_scheme": "AA"},
    )

    assert result.passed is True
    assert result.retrieved_examples == fake_examples
    assert captured_args == {
        "query": "Scrie 2 versuri despre noapte",
        "strategy": "evaluator",
        "chunk_size": 8,
        "top_k": 3,
        "n_lines": 2,
        "rhyme_scheme": "AA",
        "syllables": 8,
    }
    assert "MCP Test" in captured_messages[1]["content"]


def test_react_agent_detects_repeated_candidate_and_warns_model():
    bad = "Pe strada veche plouă iar\nȘi vântul bate-n noapte"
    attempts = [bad, bad, VALID_STANZA]
    calls = []

    def mock_slm(messages):
        calls.append([dict(m) for m in messages])
        return attempts[len(calls) - 1]

    agent = ReActLyricAgent(
        config=AgentConfig(max_iterations=3, use_rag=False),
        generator_fn=mock_slm,
    )
    result = agent.generate(
        prompt="Scrie 2 versuri",
        constraints={"lines": 2, "syllables_per_line": 8, "rhyme_scheme": "AA"},
    )

    assert result.passed is True
    assert result.iterations_used == 3
    assert result.trace[0].repeated_previous is False
    assert result.trace[1].repeated_previous is True
    assert result.trace[2].repeated_previous is False
    assert "repetat" in calls[2][-1]["content"].lower()


def test_react_agent_strips_punctuation_from_unresolved_word_observation():
    calls = []

    def mock_slm(messages):
        calls.append([dict(m) for m in messages])
        if len(calls) == 1:
            return "Pe strada veche necunoscutxyz,\nSub clar de lună stăm tăcuți."
        return VALID_STANZA

    agent = ReActLyricAgent(
        config=AgentConfig(max_iterations=2, use_rag=False),
        generator_fn=mock_slm,
    )
    agent.generate(
        prompt="Scrie 2 versuri",
        constraints={"lines": 2, "syllables_per_line": 8, "rhyme_scheme": "AA"},
    )

    feedback = calls[1][-1]["content"]
    assert "'necunoscutxyz'" in feedback
    assert "'necunoscutxyz,'" not in feedback


def test_react_agent_no_system_prompt_option():
    captured_messages = []

    def mock_slm(messages):
        captured_messages.extend(messages)
        return VALID_STANZA

    agent = ReActLyricAgent(
        config=AgentConfig(use_rag=False, use_system_prompt=False),
        generator_fn=mock_slm,
    )
    result = agent.generate(
        prompt="Scrie 2 versuri",
        constraints={"lines": 2, "syllables_per_line": 8, "rhyme_scheme": "AA"},
    )

    assert result.passed is True
    assert captured_messages[0]["role"] == "user"
    assert all(m["role"] != "system" for m in captured_messages)