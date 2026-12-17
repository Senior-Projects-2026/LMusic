from typing import Any

from mcp.server.fastmcp import FastMCP

from src.tools.rhymes import check_rhyme
from src.tools.sentiment import analyze_sentiment
from src.tools.syllables import count_syllables

mcp = FastMCP("LMusic-Tools")


@mcp.tool()
def tool_count_syllables(
    lines: list[str],
    target_syllables: list[int] | None = None,
    tolerance: int = 0,
) -> dict[str, Any]:
    """Count syllables per line in Romanian lyrics and report deviations from target counts."""
    return count_syllables(
        lines=lines, target_syllables=target_syllables, tolerance=tolerance
    )


@mcp.tool()
def tool_check_rhyme(lines: list[str], scheme: str) -> dict[str, Any]:
    """Verify whether a stanza matches a target rhyme scheme (e.g., AABB, ABAB) and return failed pairs."""
    return check_rhyme(lines=lines, scheme=scheme)


@mcp.tool()
def tool_analyze_sentiment(text: str, target_mood: str | None = None) -> dict[str, Any]:
    """Advisory check for the emotional tone of generated Romanian lyrics."""
    return analyze_sentiment(text=text, target_mood=target_mood)


@mcp.tool()
def tool_retrieve_examples(
    query: str,
    strategy: str = "evaluator",
    chunk_size: int | None = 8,
    top_k: int = 3,
    n_lines: int | None = None,
    rhyme_scheme: str | None = None,
    syllables: int | None = None,
) -> dict[str, Any]:
    """Retrieve relevant Romanian poetry examples via the hybrid RAG pipeline."""
    # Lazy import keeps mcp_server usable in environments without qdrant-client (e.g., Colab with --rag-cache).
    from src.rag.retriever import retrieve_context

    examples = retrieve_context(
        query=query,
        strategy=strategy,
        chunk_size=chunk_size,
        top_k=top_k,
        n_lines=n_lines,
        rhyme_scheme=rhyme_scheme,
        syllables=syllables,
    )
    return {"examples": examples, "count": len(examples)}


if __name__ == "__main__":
    mcp.run()