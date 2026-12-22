"""ReAct agent loop combining RAG retrieval, SLM generation, and MCP verification."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import httpx

from src.mcp_server import mcp as mcp_server
from src.tools.rhymes import check_rhyme
from src.tools.sentiment import analyze_sentiment
from src.tools.syllables import count_syllables

GeneratorFn = Callable[[list[dict[str, str]]], str]
RetrieverFn = Callable[..., list[dict[str, Any]]]

_PUNCT_STRIP = ".,;:!?…\"'„”«»()[]—–-"

_META_PREFIXES = (
    "bună",
    "iată",
    "sigur",
    "desigur",
    "îmi pare rău",
    "îmi pare rau",
    "pentru a ",
    "această ",
    "acest ",
    "aceste ",
    "sper că",
    "în continuare",
    "bineînțeles",
    "aici este",
    "aici sunt",
    "în concluzie",
    "așadar,",
)


@dataclass
class AgentConfig:
    """Configuration for the ReAct lyric-generation agent."""

    backend: str = "openai_compatible"  # "openai_compatible" | "hf_local" | "custom"
    model_name: str = "llama-3.2-3b-instruct"
    base_url: str = "http://localhost:1234/v1"
    api_key: str = "lm-studio"
    adapter_path: str | None = None
    load_in_4bit: bool = False
    temperature: float = 0.4
    repetition_penalty: float = 1.0
    max_new_tokens: int = 1024
    timeout: float = 180.0
    use_system_prompt: bool = True

    # ReAct loop settings
    max_iterations: int = 4
    syllable_tolerance: int = 0
    use_mcp_protocol: bool = True
    anti_repeat: bool = True

    # RAG settings (aligned with Experiment 2 winner)
    use_rag: bool = True
    rag_strategy: str = "evaluator"  # "standard" | "hyde" | "evaluator"
    rag_chunk_size: int = 8
    rag_top_k: int = 3


@dataclass
class IterationTrace:
    """Audit record for a single Thought -> Action -> Observation step."""

    iteration: int
    thought: str
    raw_generation: str
    candidate_lines: list[str]
    syllable_report: dict[str, Any] | None
    rhyme_report: dict[str, Any] | None
    sentiment_report: dict[str, Any] | None
    line_count_ok: bool
    syllables_ok: bool
    rhyme_ok: bool
    passed: bool
    violation_score: int
    observation: str
    repeated_previous: bool = False


@dataclass
class AgentResult:
    """Final output returned by ReActLyricAgent.generate()."""

    prompt: str
    constraints: dict[str, Any]
    lines: list[str]
    lyrics_text: str
    passed: bool
    iterations_used: int
    retrieved_examples: list[dict[str, Any]] = field(default_factory=list)
    trace: list[IterationTrace] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "constraints": self.constraints,
            "lines": self.lines,
            "lyrics_text": self.lyrics_text,
            "passed": self.passed,
            "iterations_used": self.iterations_used,
            "retrieved_examples": self.retrieved_examples,
            "trace": [asdict(step) for step in self.trace],
        }


def _default_stub_retriever(
    query: str,
    strategy: str = "standard",
    chunk_size: int = 4,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Fallback retriever used when src.rag.retriever is unavailable."""
    return []


def _resolve_retriever() -> RetrieverFn:
    """Dynamically load Matei's src.rag.retriever.retrieve_context if available."""
    try:
        module = importlib.import_module("src.rag.retriever")
        fn = getattr(module, "retrieve_context", None)
        if callable(fn):
            return fn
    except ModuleNotFoundError:
        pass
    return _default_stub_retriever


def clean_lyric_lines(raw_output: str, max_lines: int | None = None) -> list[str]:
    """Extract clean lyric lines from model output, stripping chatter and numbering."""
    cleaned: list[str] = []
    for raw in raw_output.splitlines():
        line = raw.strip()
        if not line or line.endswith(":"):
            continue
        if re.match(r"^[\(\[].*[\)\]]$", line):
            continue
        if re.match(r"^(versul|strofa|refren)\b", line, re.IGNORECASE):
            continue
        if len(line) > 120:
            continue
        lowered = line.lower()
        if any(lowered.startswith(prefix) for prefix in _META_PREFIXES):
            continue
        line = re.sub(r"^\d+[\.\)]\s*", "", line)
        line = line.strip('"*„”«» ')
        if line:
            cleaned.append(line)

    if max_lines is not None and max_lines > 0:
        return cleaned[:max_lines]
    return cleaned


class ReActLyricAgent:
    """Iterative ReAct agent that drafts Romanian lyrics and verifies them via MCP."""

    def __init__(
        self,
        config: AgentConfig | None = None,
        generator_fn: GeneratorFn | None = None,
        retriever_fn: RetrieverFn | None = None,
    ) -> None:
        self.config = config or AgentConfig()
        self._custom_retriever = retriever_fn is not None
        self.retriever_fn = retriever_fn or _resolve_retriever()
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self._repeat_retry = False

        if generator_fn is not None:
            self.generator_fn = generator_fn
        elif self.config.backend == "openai_compatible":
            self.generator_fn = self._generate_openai_compatible
        elif self.config.backend == "hf_local":
            self.generator_fn = self._generate_hf_local
        else:
            raise ValueError(
                f"Unsupported backend '{self.config.backend}'. "
                "Use 'openai_compatible', 'hf_local', or pass a custom generator_fn."
            )

    def _generate_openai_compatible(self, messages: list[dict[str, str]]) -> str:
        """Call a local OpenAI-compatible server (LM Studio, Ollama, vLLM)."""
        temp = self.config.temperature
        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": min(temp + 0.3, 1.0) if self._repeat_retry else temp,
            "max_tokens": self.config.max_new_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self._repeat_retry:
            payload["frequency_penalty"] = 0.2
        headers = {"Authorization": f"Bearer {self.config.api_key}"}
        response = httpx.post(
            f"{self.config.base_url.rstrip('/')}/chat/completions",
            json=payload,
            headers=headers,
            timeout=self.config.timeout,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

    def _generate_hf_local(self, messages: list[dict[str, str]]) -> str:
        """Generate locally using HuggingFace Transformers + optional PEFT/QLoRA adapters."""
        import torch

        if self._hf_model is None or self._hf_tokenizer is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer_source = self.config.adapter_path or self.config.model_name
            self._hf_tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)

            model_kwargs: dict[str, Any] = {"device_map": "auto"}
            if self.config.load_in_4bit:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
            else:
                model_kwargs["torch_dtype"] = torch.float16

            base_model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                **model_kwargs,
            )
            if self.config.adapter_path:
                from peft import PeftModel

                self._hf_model = PeftModel.from_pretrained(
                    base_model, self.config.adapter_path
                )
            else:
                self._hf_model = base_model
            self._hf_model.eval()

        prompt_text = self._hf_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # add_special_tokens=False prevents duplicating Llama 3.2's <|begin_of_text|> token.
        inputs = self._hf_tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=False
        ).to(self._hf_model.device)

        pad_token_id = (
            self._hf_tokenizer.pad_token_id
            if self._hf_tokenizer.pad_token_id is not None
            else self._hf_tokenizer.eos_token_id
        )
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.max_new_tokens,
            "pad_token_id": pad_token_id,
            "use_cache": True,
        }
        if self._repeat_retry:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = min(max(self.config.temperature + 0.3, 0.4), 1.0)
            gen_kwargs["repetition_penalty"] = max(self.config.repetition_penalty, 1.08)
        else:
            gen_kwargs["do_sample"] = self.config.temperature > 0
            if gen_kwargs["do_sample"]:
                gen_kwargs["temperature"] = self.config.temperature
            if self.config.repetition_penalty != 1.0:
                gen_kwargs["repetition_penalty"] = self.config.repetition_penalty

        with torch.no_grad():
            outputs = self._hf_model.generate(**inputs, **gen_kwargs)
        generated_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
        text = self._hf_tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return text.replace("<|eot_id|>", "").replace("<|end_of_text|>", "").strip()

    @staticmethod
    def _run_coro(coro: Any) -> Any:
        """Execute an async MCP call cleanly whether an event loop is running or not."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    def _call_mcp_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke a registered tool on the LMusic FastMCP server or directly."""
        if not self.config.use_mcp_protocol:
            if tool_name == "tool_count_syllables":
                return count_syllables(**arguments)
            if tool_name == "tool_check_rhyme":
                return check_rhyme(**arguments)
            if tool_name == "tool_analyze_sentiment":
                return analyze_sentiment(**arguments)
            if tool_name == "tool_retrieve_examples":
                from src.rag.retriever import retrieve_context

                examples = retrieve_context(**arguments)
                return {"examples": examples, "count": len(examples)}
            raise ValueError(f"Unknown tool: {tool_name}")

        async def _invoke() -> dict[str, Any]:
            raw = await mcp_server.call_tool(tool_name, arguments)
            if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
                return raw[1]
            if isinstance(raw, dict):
                return raw
            if isinstance(raw, list) and raw:
                first = raw[0]
                text = getattr(first, "text", None)
                if isinstance(text, str):
                    return json.loads(text)
            raise RuntimeError(f"Unexpected MCP response payload for {tool_name}: {raw!r}")

        return self._run_coro(_invoke())

    def _build_system_prompt(self) -> str:
        return (
            "Ești un textier profesionist de muzică în limba română. "
            "Scrii STRICT versurile cerute, fără saluturi, fără titluri, fără numerotare "
            "(fără '1.', 'Refren:', etc.) și fără explicații la început sau la final. "
            "Respectă cu strictețe numărul de versuri, numărul de silabe pe fiecare vers "
            "și schema de rimă specificată."
        )

    def _build_initial_user_prompt(
        self,
        prompt: str,
        constraints: dict[str, Any],
        examples: list[dict[str, Any]],
    ) -> str:
        parts = [f"Cerință: {prompt}"]

        constraint_lines: list[str] = []
        if constraints.get("lines") is not None:
            constraint_lines.append(f"- Număr exact de versuri: {constraints['lines']}")
        if constraints.get("syllables_per_line") is not None:
            tol = constraints.get("tolerance", self.config.syllable_tolerance)
            tol_note = f" (toleranță ±{tol})" if tol else " (exact)"
            constraint_lines.append(
                f"- Silabe pe fiecare vers: {constraints['syllables_per_line']}{tol_note}"
            )
        if constraints.get("rhyme_scheme"):
            constraint_lines.append(f"- Schemă de rimă: {constraints['rhyme_scheme']}")
        if constraints.get("sentiment"):
            constraint_lines.append(f"- Ton / emoție dorită: {constraints['sentiment']}")

        if constraint_lines:
            parts.append("Constrângeri obligatorii:\n" + "\n".join(constraint_lines))

        if examples:
            formatted_ex = []
            for idx, ex in enumerate(examples, 1):
                snippet = ex.get("text") or ex.get("lyrics") or str(ex)
                author, title = ex.get("author"), ex.get("title")
                header = (
                    f"Exemplu {idx} ({author}, «{title}»)"
                    if author and title
                    else f"Exemplu {idx}"
                )
                formatted_ex.append(f"{header}:\n{snippet.strip()}")
            parts.append(
                "Exemple stilistice relevante (folosește-le doar ca inspirație de ritm și atmosferă, nu le copia):\n"
                + "\n\n".join(formatted_ex)
            )

        parts.append("Returnează DOAR versurile strofei, câte unul pe linie.")
        return "\n\n".join(parts)

    def _verify_candidate(
        self,
        lines: list[str],
        constraints: dict[str, Any],
    ) -> tuple[
        dict[str, Any] | None,
        dict[str, Any] | None,
        dict[str, Any] | None,
        bool,
        bool,
        bool,
        int,
        str,
    ]:
        """Run deterministic MCP verification tools and format a structured Observation."""
        exp_lines: int | None = constraints.get("lines")
        exp_syllables: int | None = constraints.get("syllables_per_line")
        exp_scheme: str | None = constraints.get("rhyme_scheme")
        tolerance: int = constraints.get("tolerance", self.config.syllable_tolerance)

        target_len = exp_lines or (len(exp_scheme) if exp_scheme else None)
        issues: list[str] = []
        violation_score = 0

        # 1. Line count check
        line_count_ok = True
        if target_len is not None and len(lines) != target_len:
            line_count_ok = False
            violation_score += abs(len(lines) - target_len) * 3
            issues.append(
                f"- Număr de versuri greșit: ai scris {len(lines)} versuri, dar sunt necesare exact {target_len}."
            )

        # 2. Syllable count check via MCP tool
        syllable_report: dict[str, Any] | None = None
        syllables_ok = True
        if exp_syllables is not None:
            if not lines:
                syllables_ok = False
                violation_score += 5
                issues.append("- Nu ai generat niciun vers valid.")
            else:
                syllable_report = self._call_mcp_tool(
                    "tool_count_syllables",
                    {
                        "lines": lines,
                        "target_syllables": [exp_syllables],
                        "tolerance": tolerance,
                    },
                )
                syllables_ok = bool(syllable_report["passed"]) and line_count_ok
                for item in syllable_report["lines"]:
                    if not item["matched"]:
                        diff = item["difference"]
                        violation_score += abs(diff)
                        direction = (
                            f"cu {diff} silabe în plus"
                            if diff > 0
                            else f"cu {abs(diff)} silabe în minus"
                        )
                        issues.append(
                            f"- Versul {item['line_index'] + 1} (\"{item['text']}\") are "
                            f"{item['actual_syllables']} silabe în loc de {exp_syllables} ({direction})."
                        )

        # 3. Rhyme scheme check via MCP tool
        rhyme_report: dict[str, Any] | None = None
        rhyme_ok = True
        if exp_scheme:
            if len(lines) != len(exp_scheme):
                rhyme_ok = False
                violation_score += 3
            else:
                rhyme_report = self._call_mcp_tool(
                    "tool_check_rhyme",
                    {"lines": lines, "scheme": exp_scheme},
                )
                if "error" in rhyme_report:
                    raise RuntimeError(rhyme_report["error"])
                rhyme_ok = bool(rhyme_report["passed"])

                endings = rhyme_report.get("endings", [])
                for idx, tail in enumerate(endings):
                    if not tail:
                        raw_last = lines[idx].split()[-1] if lines[idx].split() else ""
                        last_word = raw_last.strip(_PUNCT_STRIP) or raw_last
                        violation_score += 2
                        issues.append(
                            f"- Versul {idx + 1} se termină cu cuvântul '{last_word}', "
                            "care nu poate fi validat fonetic pentru rimă (cuvânt necunoscut sau accent ambiguu). "
                            "Înlocuiește ultimul cuvânt cu unul clar în limba română."
                        )

                for pair in rhyme_report.get("failed_pairs", []):
                    if not pair["expected_ending"] or not pair["actual_ending"]:
                        continue
                    violation_score += 2
                    l1 = pair["expected_line"] + 1
                    l2 = pair["actual_line"] + 1
                    issues.append(
                        f"- Schema de rimă {exp_scheme} (eticheta '{pair['label']}') este încălcată: "
                        f"versul {l2} (\"{lines[pair['actual_line']]}\", terminație fonetică [{pair['actual_ending']}]) "
                        f"nu rimează cu versul {l1} (\"{lines[pair['expected_line']]}\", terminație [{pair['expected_ending']}])."
                    )

        # 4. Advisory sentiment check via MCP tool
        sentiment_report: dict[str, Any] | None = None
        if lines:
            sentiment_report = self._call_mcp_tool(
                "tool_analyze_sentiment",
                {"text": "\n".join(lines)},
            )

        if not issues:
            observation = "Toate constrângerile deterministe (număr versuri, silabe și rimă) au fost validate cu succes."
        else:
            observation = "Verificarea deterministă MCP a detectat următoarele erori:\n" + "\n".join(
                issues
            )

        return (
            syllable_report,
            rhyme_report,
            sentiment_report,
            line_count_ok,
            syllables_ok,
            rhyme_ok,
            violation_score,
            observation,
        )

    def _retrieve_examples(
        self,
        prompt: str,
        constraints: dict[str, Any],
    ) -> list[dict[str, Any]]:
        exp_lines: int | None = constraints.get("lines")
        exp_scheme: str | None = constraints.get("rhyme_scheme")
        exp_syllables: int | None = constraints.get("syllables_per_line")

        if not self._custom_retriever and self.config.use_mcp_protocol:
            payload = self._call_mcp_tool(
                "tool_retrieve_examples",
                {
                    "query": prompt,
                    "strategy": self.config.rag_strategy,
                    "chunk_size": self.config.rag_chunk_size,
                    "top_k": self.config.rag_top_k,
                    "n_lines": exp_lines,
                    "rhyme_scheme": exp_scheme,
                    "syllables": exp_syllables,
                },
            )
            return payload.get("examples", [])

        sig = inspect.signature(self.retriever_fn)
        kwargs: dict[str, Any] = {}
        if "strategy" in sig.parameters:
            kwargs["strategy"] = self.config.rag_strategy
        if "chunk_size" in sig.parameters:
            kwargs["chunk_size"] = self.config.rag_chunk_size
        if "top_k" in sig.parameters:
            kwargs["top_k"] = self.config.rag_top_k
        if "n_lines" in sig.parameters and exp_lines is not None:
            kwargs["n_lines"] = exp_lines
        if "rhyme_scheme" in sig.parameters and exp_scheme:
            kwargs["rhyme_scheme"] = exp_scheme
        if "syllables" in sig.parameters and exp_syllables is not None:
            kwargs["syllables"] = exp_syllables
        return self.retriever_fn(prompt, **kwargs)

    def generate(
        self,
        prompt: str,
        constraints: dict[str, Any] | None = None,
    ) -> AgentResult:
        """Run the full RAG + ReAct + MCP verification loop for a lyric request."""
        active_constraints = dict(constraints or {})
        exp_lines: int | None = active_constraints.get("lines")
        exp_scheme: str | None = active_constraints.get("rhyme_scheme")
        max_lines = exp_lines or (len(exp_scheme) if exp_scheme else None)

        examples: list[dict[str, Any]] = []
        if self.config.use_rag:
            examples = self._retrieve_examples(prompt, active_constraints)

        messages: list[dict[str, str]] = []
        if self.config.use_system_prompt:
            messages.append({"role": "system", "content": self._build_system_prompt()})
        messages.append(
            {
                "role": "user",
                "content": self._build_initial_user_prompt(
                    prompt, active_constraints, examples
                ),
            }
        )

        traces: list[IterationTrace] = []
        best_lines: list[str] = []
        best_score = 10**9
        prev_lines: list[str] | None = None

        self._repeat_retry = False
        try:
            for step in range(1, self.config.max_iterations + 1):
                thought = (
                    f"Iterația {step}/{self.config.max_iterations}: "
                    + (
                        f"generez strofa inițială folosind {len(examples)} exemple RAG."
                        if step == 1
                        else (
                            "reîncerc rescrierea cu variație crescută după repetiția anterioară."
                            if self._repeat_retry
                            else "rescriu strofa pentru a corecta abaterile de silabe/rimă semnalate de MCP."
                        )
                    )
                )

                raw_output = self.generator_fn(messages)
                candidate_lines = clean_lyric_lines(raw_output, max_lines=max_lines)
                repeated_previous = (
                    prev_lines is not None
                    and bool(candidate_lines)
                    and [line.strip().lower() for line in candidate_lines]
                    == [line.strip().lower() for line in prev_lines]
                )
                prev_lines = candidate_lines

                (
                    syl_rep,
                    rhyme_rep,
                    sent_rep,
                    line_ok,
                    syl_ok,
                    rhyme_ok,
                    score,
                    observation,
                ) = self._verify_candidate(candidate_lines, active_constraints)

                passed = line_ok and syl_ok and rhyme_ok
                traces.append(
                    IterationTrace(
                        iteration=step,
                        thought=thought,
                        raw_generation=raw_output,
                        candidate_lines=candidate_lines,
                        syllable_report=syl_rep,
                        rhyme_report=rhyme_rep,
                        sentiment_report=sent_rep,
                        line_count_ok=line_ok,
                        syllables_ok=syl_ok,
                        rhyme_ok=rhyme_ok,
                        passed=passed,
                        violation_score=score,
                        observation=observation,
                        repeated_previous=repeated_previous,
                    )
                )

                if candidate_lines and score < best_score:
                    best_score = score
                    best_lines = candidate_lines

                if passed:
                    return AgentResult(
                        prompt=prompt,
                        constraints=active_constraints,
                        lines=candidate_lines,
                        lyrics_text="\n".join(candidate_lines),
                        passed=True,
                        iterations_used=step,
                        retrieved_examples=examples,
                        trace=traces,
                    )

                self._repeat_retry = bool(repeated_previous and self.config.anti_repeat)
                repeat_note = (
                    "\n\nATENȚIE: Ai repetat exact varianta anterioară fără să o modifici! "
                    "Nu copia versurile de mai sus: schimbă formularea și cuvintele de la finalul versurilor greșite."
                    if repeated_previous
                    else ""
                )

                messages.append(
                    {
                        "role": "assistant",
                        "content": "\n".join(candidate_lines) or raw_output,
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"{observation}{repeat_note}\n\n"
                            "Rescrie strofa astfel încât să repari TOATE problemele de mai sus. "
                            "Returnează STRICT versurile finale, fără explicații."
                        ),
                    }
                )
        finally:
            self._repeat_retry = False

        return AgentResult(
            prompt=prompt,
            constraints=active_constraints,
            lines=best_lines,
            lyrics_text="\n".join(best_lines),
            passed=False,
            iterations_used=len(traces),
            retrieved_examples=examples,
            trace=traces,
        )