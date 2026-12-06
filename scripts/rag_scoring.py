"""RAGAS scoring for captured retrievals, independent of retrieval execution."""

from __future__ import annotations

import asyncio
import math
import os
import re
from importlib.metadata import version
from pathlib import Path

from scripts.evaluate_rag import digest, read_json, save


def reviewed_references(path, allow_ai=False):
    """Load complete labels; AI references require an explicit opt-in."""
    if path is None:
        return {}
    packet = read_json(path)
    ai = packet.get("status") == "ai_labeled"
    if packet.get("status") != "reviewed" and not (ai and allow_ai):
        raise ValueError(
            "Reference packet must have status=reviewed; "
            "AI labels need --allow-ai-references"
        )
    if ai and (
        packet.get("human_validated") is not False
        or not packet.get("annotation_metadata")
    ):
        raise ValueError("AI packet must retain its annotation provenance")
    references = {}
    for row in packet["candidates"]:
        if type(row.get("relevant")) is not bool:
            raise ValueError("Every reference needs a boolean relevant decision")
        if (
            not str(row.get("reviewer") or "").strip()
            or not str(row.get("rationale") or "").strip()
        ):
            raise ValueError("Every reference needs a reviewer and rationale")
        if ai and not (row["reviewer"] == "AI" or row["reviewer"].startswith("AI:")):
            raise ValueError("AI references must identify reviewer as AI")
        judgments = references.setdefault(row["golden_id"], {})
        if row["poem_id"] in judgments:
            raise ValueError("Duplicate query/poem judgment")
        judgments[row["poem_id"]] = row["relevant"]
    return references


class RagasMetrics:
    """Pinned legacy API with a local OpenAI-compatible chat judge."""

    def __init__(self, judge):
        # No hosted judge/embedding service or analytics is configured here.
        os.environ["RAGAS_DO_NOT_TRACK"] = "true"
        os.environ["LANGSMITH_TRACING"] = "false"
        from langchain_openai import ChatOpenAI
        from ragas.dataset_schema import SingleTurnSample
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            ContextRelevance,
            IDBasedContextPrecision,
            IDBasedContextRecall,
        )
        from ragas.run_config import RunConfig

        if version("ragas") != "0.3.8":
            raise ValueError(
                "Install requirements-eval.txt: scoring requires ragas==0.3.8"
            )
        self.sample = SingleTurnSample
        llm = ChatOpenAI(
            model=judge["model"],
            base_url=judge["base_url"],
            api_key=os.environ.get("LMUSIC_JUDGE_API_KEY", "lm-studio"),
            temperature=0,
            max_tokens=1024,
            timeout=120,
            max_retries=0,
        )
        wrapped = LangchainLLMWrapper(
            llm,
            run_config=RunConfig(timeout=150, max_retries=1),
            bypass_n=True,
            bypass_temperature=True,
        )
        self.metrics = {
            "context_precision": IDBasedContextPrecision(),
            "context_recall": IDBasedContextRecall(),
            "context_relevancy": ContextRelevance(llm=wrapped),
        }

    async def score(self, name, payload):
        return await asyncio.wait_for(
            self.metrics[name].single_turn_ascore(self.sample(**payload)), timeout=150
        )


async def score_case(record, references, metrics, cached_relevancy=None):
    names = ("context_precision", "context_recall", "context_relevancy")
    output = {
        "golden_id": record["golden_id"],
        "strategy": record["strategy"],
        "chunk_size": record["chunk_size"],
        "scores": {name: None for name in names},
        "status": {},
        "errors": {},
    }
    if record["status"] != "ok":
        output["status"] = dict.fromkeys(names, "retrieval_error")
        return output
    hits = record["hits"]
    ids = list(dict.fromkeys(hit["poem_id"] for hit in hits))
    judgments = references.get(record["golden_id"], {})
    positives = [poem for poem, relevant in judgments.items() if relevant]
    output["unjudged_poem_ids"] = [poem for poem in ids if poem not in judgments]
    payloads = {
        "context_precision": {
            "retrieved_context_ids": ids,
            "reference_context_ids": positives,
        },
        "context_recall": {
            "retrieved_context_ids": ids,
            "reference_context_ids": positives,
        },
        "context_relevancy": {
            "user_input": record["query"],
            "retrieved_contexts": [h["text"] for h in hits],
        },
    }
    for name in names:
        if name == "context_relevancy" and cached_relevancy is not None:
            status, value = cached_relevancy
            if status not in ("ok", "no_contexts") or (
                status == "ok"
                and (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                )
            ):
                raise ValueError("Invalid cached relevance")
            if (not hits) != (status == "no_contexts"):
                raise ValueError("Cached relevance context status mismatch")
            output["status"][name] = status
            output["scores"][name] = value if status == "ok" else None
            continue
        if name != "context_relevancy":
            if not judgments:
                output["status"][name] = "references_pending"
                continue
            if not positives and name == "context_recall":
                output["status"][name] = "no_positive_references"
                continue
            if output["unjudged_poem_ids"]:
                output["status"][name] = "unjudged_retrievals"
                continue
        if not hits and name != "context_recall":
            output["status"][name] = "no_contexts"
            continue
        try:
            value = float(await metrics.score(name, payloads[name]))
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid metric value: {value}")
            output["scores"][name] = value
            output["status"][name] = "ok"
        except Exception as error:
            output["status"][name] = "metric_error"
            output["errors"][name] = str(error)
    return output


def score_run(
    config,
    workspace,
    repeat,
    reference_path,
    judge_tag,
    score_name,
    allow_ai_references=False,
    reuse_relevancy=None,
):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", score_name):
        raise ValueError("score-name must contain only letters, digits, _ or -")
    references = reviewed_references(reference_path, allow_ai=allow_ai_references)
    run = workspace / "runs" / f"repeat_{repeat}"
    capture_metadata = run / "metadata.json"
    capture_info = read_json(capture_metadata)
    if "prepared_sha256" in capture_info:
        if digest(workspace / "prepared.json") != capture_info["prepared_sha256"]:
            raise ValueError("Prepared corpus metadata changed since capture")
    if references:
        eligible = set(read_json(workspace / "prepared.json")["common_poem_ids"])
        if any(
            poem not in eligible
            for judgments in references.values()
            for poem in judgments
        ):
            raise ValueError("Reference poem not in this run's eligible corpus")
    paths = sorted((run / "cases").glob("*.json"))
    if not paths:
        raise ValueError("No captured cases to score")
    reused = {}
    reuse_metadata = None
    if reuse_relevancy:
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", reuse_relevancy)
            or reuse_relevancy == score_name
        ):
            raise ValueError("Invalid relevance source score name")
        source = run / "scores" / reuse_relevancy
        source_meta = read_json(source / "metadata.json")
        if (
            source_meta["capture_metadata_sha256"] != digest(capture_metadata)
            or source_meta["judge"] != config["judge"]
            or source_meta["judge_tag"] != judge_tag
            or source_meta["ragas_version"] != version("ragas")
        ):
            raise ValueError("Relevance source capture/judge/version mismatch")
        for path in paths:
            if source_meta["case_sha256"].get(path.name) != digest(path):
                raise ValueError("Relevance source case changed")
            scored = read_json(source / path.name)
            reused[path.name] = (
                scored["status"]["context_relevancy"],
                scored["scores"]["context_relevancy"],
            )
        reuse_metadata = {
            "score_name": reuse_relevancy,
            "metadata_sha256": digest(source / "metadata.json"),
            "scores_sha256": {p.name: digest(source / p.name) for p in paths},
        }
    metadata = {
        "capture_metadata_sha256": digest(capture_metadata),
        "case_sha256": {p.name: digest(p) for p in paths},
        "references_sha256": digest(reference_path) if reference_path else None,
        "reference_annotation": read_json(reference_path).get("annotation_metadata")
        if reference_path
        else None,
        "reference_kind": (
            "ai_labeled"
            if read_json(reference_path).get("status") == "ai_labeled"
            else "human_reviewed"
        )
        if reference_path
        else "pending",
        "reused_relevancy": reuse_metadata,
        "judge": config["judge"],
        "judge_tag": judge_tag,
        "ragas_version": version("ragas"),
        "package_versions": {
            package: version(package)
            for package in ("langchain-core", "langchain-openai", "openai")
        },
        "scoring_source_sha256": digest(Path(__file__)),
        "scoring_schema": 1,
    }
    destination = run / "scores" / score_name
    meta_path = destination / "metadata.json"
    if meta_path.exists() and read_json(meta_path) != metadata:
        raise ValueError("Scoring inputs changed; use a new --score-name")
    metrics = RagasMetrics(config["judge"])
    save(meta_path, metadata)

    async def execute():
        failures = 0
        for path in paths:
            target = destination / path.name
            if (
                target.exists()
                and "metric_error" not in read_json(target)["status"].values()
            ):
                continue
            output = await score_case(
                read_json(path), references, metrics, reused.get(path.name)
            )
            save(target, output)
            failures += int("metric_error" in output["status"].values())
            print("SCORED", path.name, output["status"], flush=True)
        return failures

    return asyncio.run(execute())
