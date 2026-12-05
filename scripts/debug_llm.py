"""Show exactly what the chat model returns (answer, reasoning, tokens, time).

python scripts/debug_llm.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openai import OpenAI  # noqa: E402

from src.rag.config import get_settings  # noqa: E402
from src.rag.retriever import HYDE_SCHEMA, hyde_messages  # noqa: E402

s = get_settings()
client = OpenAI(base_url=s.llm_base_url, api_key=s.llm_api_key, timeout=300)
print(f"model: {s.chat_model}")
for label, extra in [
    ("plain text", {}),
    (
        "json schema",
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": True,
                    "schema": HYDE_SCHEMA,
                },
            }
        },
    ),
]:
    started = time.perf_counter()
    resp = client.chat.completions.create(
        model=s.chat_model,
        messages=hyde_messages("dragoste pierdută", "4 versuri"),
        temperature=0.7,
        max_tokens=400,
        **extra,
    )
    choice = resp.choices[0]
    msg = choice.message
    reasoning = getattr(msg, "reasoning_content", None) or ""
    print(
        f"\n--- {label}: {time.perf_counter() - started:.1f}s, "
        f"finish_reason={choice.finish_reason}, usage={resp.usage}"
    )
    print(f"reasoning ({len(reasoning)} chars): {reasoning[:300]!r}")
    print(f"content: {(msg.content or '')[:600]!r}")
