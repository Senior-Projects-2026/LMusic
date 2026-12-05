"""Chat clients used by the HyDE and evaluator strategies.

`LMStudioLLM` calls /v1/chat/completions. With a JSON schema it uses
`response_format={"type": "json_schema", ...}` so LM Studio constrains the
output. Only `message.content` is read; any leftover <think> block is
removed as a safety net for reasoning models.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Protocol

from src.rag.config import Settings

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_schema: dict[str, Any] | None = None,
    ) -> str: ...


def clean_output(text: str) -> str:
    text = _THINK.sub("", text or "")
    if "</think>" in text:  # template opened <think> before the output
        text = text.split("</think>")[-1]
    lowered = text.lower()
    if "<think>" in lowered:  # never closed: the rest is reasoning
        text = text[: lowered.index("<think>")]
    return text.strip()


def parse_json(text: str) -> Any:
    text = _FENCE.sub("", clean_output(text)).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"model did not return valid JSON: {text[:200]!r}") from exc


def chat_json(
    llm: LLM,
    messages: list[dict[str, str]],
    schema: dict[str, Any],
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> Any:
    raw = llm.chat(messages, temperature, max_tokens, json_schema=schema)
    return parse_json(raw)


class LMStudioLLM:
    def __init__(self, settings: Settings, client=None):
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                timeout=settings.http_timeout,
            )
        self._client = client
        self.model = settings.chat_model

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        kwargs: dict[str, Any] = {}
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": True,
                    "schema": json_schema,
                },
            }
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
        except Exception as exc:
            raise LLMError(f"chat request failed: {exc}") from exc
        message = resp.choices[0].message
        content = clean_output(message.content or "")
        if not content:
            if getattr(message, "reasoning_content", None):
                raise LLMError(
                    "model spent its tokens thinking and gave no answer; "
                    "turn thinking off in LM Studio (see docs/rag_pipeline.md)"
                )
            reason = getattr(resp.choices[0], "finish_reason", None)
            raise LLMError(f"model returned an empty answer (finish_reason={reason})")
        return content


class FakeLLM:
    """Scripted LLM for tests.

    `responder(messages, json_schema)` returns the raw text; every call is
    recorded in `calls`.
    """

    def __init__(self, responder: Callable[[list, dict | None], str]):
        self._responder = responder
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, temperature=0.0, max_tokens=512, json_schema=None):
        self.calls.append(
            {"messages": messages, "temperature": temperature, "schema": json_schema}
        )
        return clean_output(self._responder(messages, json_schema))
