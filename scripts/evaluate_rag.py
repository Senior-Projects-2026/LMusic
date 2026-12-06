"""Capture/resume Experiment 2 retrievals and score them separately with RAGAS."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    """Replace complete JSON files, never append partial result records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def load_manifest(path):
    config = read_json(path)
    for name, expected in config["inputs_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Input changed since manifest creation: {name}")
    golden = read_json(ROOT / config["golden_dataset"])
    if len({item["id"] for item in golden}) != len(golden):
        raise ValueError("Duplicate Golden IDs")
    return config, {item["id"]: item for item in golden}


def prepare(config, workspace, poem_limit=None):
    """Freeze a matched poem pool without touching the original corpora."""
    target = workspace / "prepared.json"
    if target.exists():
        info = read_json(target)
        if info["inputs_sha256"] != config["inputs_sha256"]:
            raise ValueError("Workspace belongs to different inputs; use a new folder")
        if info.get("poem_limit") != poem_limit:
            raise ValueError("Poem limit changed; use a new workspace")
        for name, expected in info["corpus_sha256"].items():
            if digest(workspace / name) != expected:
                raise ValueError(f"Prepared corpus changed: {name}")
        return info
    # Do not silently adopt a partial preparation or a pre-existing index.
    if workspace.exists() and any(workspace.iterdir()):
        raise ValueError("Preparation requires an empty/new workspace")
    pools = {}
    for size in config["chunk_sizes"]:
        source = ROOT / f"data/corpus/chunks_{size}.jsonl"
        pools[size] = {
            json.loads(line)["poem_id"]
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    common = set.intersection(*pools.values())
    if not common:
        raise ValueError("No common poems across chunk sizes")
    if poem_limit is not None:
        if poem_limit < 1:
            raise ValueError("poem_limit must be positive")
        # A deterministic development sample, never a production benchmark.
        common = set(
            sorted(common, key=lambda x: hashlib.sha256(x.encode()).hexdigest())[
                :poem_limit
            ]
        )
    info = {
        "inputs_sha256": config["inputs_sha256"],
        "common_poem_ids": sorted(common),
        "poem_limit": poem_limit,
        "scope": "development_corpus" if poem_limit else "matched_full_corpus",
        "counts": {},
        "corpus_sha256": {},
    }
    for size in config["chunk_sizes"]:
        destination = workspace / "corpus" / f"chunks_{size}.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with (
            (ROOT / f"data/corpus/chunks_{size}.jsonl").open(
                encoding="utf-8"
            ) as source,
            destination.open("w", encoding="utf-8") as output,
        ):
            for line in source:
                if line.strip() and json.loads(line)["poem_id"] in common:
                    output.write(line.rstrip("\r\n") + "\n")
                    count += 1
        info["counts"][str(size)] = {
            "chunks": count,
            "poems": len(common),
            "excluded_poems": len(pools[size] - common),
        }
        info["corpus_sha256"][destination.relative_to(workspace).as_posix()] = digest(
            destination
        )
    save(target, info)
    return info


def experiment_settings(workspace):
    from src.rag.config import get_settings

    return replace(
        get_settings(),
        collection="eval",
        qdrant_path=workspace / "qdrant",
        corpus_path=workspace / "corpus" / "stanzas.jsonl",
        bm25_params_path=workspace / "corpus" / "bm25.json",
    )


def embedding_identity(settings, model_tag):
    return {
        "model_tag": model_tag,
        "base_url": settings.llm_base_url,
        "embed_model": settings.embed_model,
        "embed_kind": settings.embed_kind,
        "embed_dim": settings.embed_dim,
    }


def build_indexes(config, workspace, settings, model_tag):
    from src.rag.config import chunk_layout
    from src.rag.embeddings import LMStudioEmbedder
    from src.rag.indexer import build_one

    embedder = LMStudioEmbedder(settings)
    identity = embedding_identity(settings, model_tag)
    for size in config["chunk_sizes"]:
        marker = workspace / f"index_{size}.json"
        layout = chunk_layout(settings, size)
        expected = {**identity, "corpus_sha256": digest(layout.corpus_path)}
        if marker.exists():
            metadata = read_json(marker)
            if metadata != {**expected, "bm25_sha256": digest(layout.bm25_params_path)}:
                raise ValueError("Index settings changed; use a new workspace")
            if not layout.qdrant_path.exists():
                raise ValueError("Index folder missing; use a new workspace")
            continue
        if layout.qdrant_path.exists():
            raise ValueError("Unfinished index exists; use a new workspace")
        build_one(settings, layout, embedder, False, None, 32)
        save(marker, {**expected, "bm25_sha256": digest(layout.bm25_params_path)})


def capture(config, golden, workspace, settings, ids, model_tag, repeat):
    from src.rag.config import chunk_layout
    from src.rag.retriever import Retriever

    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    identity = {
        "inputs_sha256": config["inputs_sha256"],
        "code_revision": revision,
        "model": embedding_identity(settings, model_tag),
        "chat_model": settings.chat_model,
        "top_k": config["top_k"],
        "form_filters": config["form_filters"],
        "repeat": repeat,
        "ids": ids,
        "strategies": config["strategies"],
        "chunk_sizes": config["chunk_sizes"],
        "prepared_sha256": digest(workspace / "prepared.json"),
    }
    run = workspace / "runs" / f"repeat_{repeat}"
    metadata = run / "metadata.json"
    if metadata.exists() and read_json(metadata) != identity:
        raise ValueError("Resume settings changed; use another repeat/workspace")
    save(metadata, identity)
    failed = 0
    for size in config["chunk_sizes"]:
        marker = workspace / f"index_{size}.json"
        layout = chunk_layout(settings, size)
        expected = {
            **embedding_identity(settings, model_tag),
            "corpus_sha256": digest(layout.corpus_path),
            "bm25_sha256": digest(layout.bm25_params_path),
        }
        if read_json(marker) != expected:
            raise ValueError(f"Index metadata mismatch for size {size}")
        retriever = Retriever.from_settings(settings)
        try:
            for strategy in config["strategies"]:
                for golden_id in ids:
                    path = run / "cases" / f"{golden_id}_{strategy}_{size}.json"
                    if path.exists() and read_json(path)["status"] == "ok":
                        continue
                    item = golden[golden_id]
                    constraints = item["expected_constraints"]
                    record = {
                        "golden_id": golden_id,
                        "query": item["prompt"],
                        "strategy": strategy,
                        "chunk_size": size,
                        "repeat": repeat,
                    }
                    try:
                        result = retriever.retrieve(
                            item["prompt"],
                            strategy=strategy,
                            chunk_size=size,
                            top_k=config["top_k"],
                            n_lines=constraints.get("lines")
                            if config["form_filters"]
                            else None,
                            rhyme_scheme=constraints.get("rhyme_scheme")
                            if config["form_filters"]
                            else None,
                            syllables=constraints.get("syllables_per_line")
                            if config["form_filters"]
                            else None,
                        )
                        record.update(
                            status="ok",
                            trace=result.trace,
                            hits=[
                                {
                                    "rank": rank,
                                    "chunk_id": hit.stanza.id,
                                    "poem_id": hit.stanza.poem_id,
                                    "score": hit.score,
                                    **hit.stanza.to_payload(),
                                }
                                for rank, hit in enumerate(result.hits, 1)
                            ],
                        )
                    except Exception as error:
                        failed += 1
                        record.update(status="error", error=str(error), hits=[])
                    save(path, record)
                    print(path.name, record["status"], flush=True)
        finally:
            retriever.close()
    return failed


def export_candidates(workspace, repeat):
    """Blind candidate packet, kept separate from future reviewed references."""
    run = workspace / "runs" / f"repeat_{repeat}"
    pooled = {}
    for path in sorted((run / "cases").glob("*.json")):
        record = read_json(path)
        if record["status"] != "ok":
            continue
        for hit in record["hits"]:
            key = (record["golden_id"], hit["poem_id"])
            candidate = pooled.setdefault(
                key,
                {
                    "golden_id": key[0],
                    "query": record["query"],
                    "poem_id": key[1],
                    "title": hit["title"],
                    "author": hit["author"],
                    "source_url": hit["source_url"],
                    "texts": [],
                    "relevant": None,
                    "reviewer": None,
                    "rationale": None,
                },
            )
            if hit["text"] not in candidate["texts"]:
                candidate["texts"].append(hit["text"])
    ordered = sorted(
        pooled.values(),
        key=lambda row: hashlib.sha256(
            f"{row['golden_id']}:{row['poem_id']}".encode()
        ).hexdigest(),
    )
    # A fresh packet never overwrites a reviewer's edits.
    destination = run / "candidates.unreviewed.json"
    if destination.exists():
        raise ValueError("Candidate packet exists; copy/review it before re-exporting")
    save(destination, {"status": "unreviewed", "candidates": ordered})
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/evaluation/rag_benchmark.json"
    )
    parser.add_argument(
        "--workspace", type=Path, default=ROOT / "data/raw/rag_evaluation"
    )
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--export-candidates", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--report-output", type=Path)
    parser.add_argument("--references", type=Path, help="Reviewed annotation packet")
    parser.add_argument(
        "--allow-ai-references",
        action="store_true",
        help="Use explicitly AI-labeled references; never human gold",
    )
    parser.add_argument(
        "--reuse-relevancy",
        help="Reuse an existing score set with identical cases and judge",
    )
    parser.add_argument("--judge-tag", help="Actual judge model build and quantization")
    parser.add_argument("--score-name", default="default")
    parser.add_argument("--poem-limit", type=int, help="Development-only corpus sample")
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--model-tag", help="Actual embedding/chat builds and quantizations"
    )
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args(argv)
    if not any(
        (
            args.prepare,
            args.build,
            args.run,
            args.export_candidates,
            args.score,
            args.report,
        )
    ):
        parser.error("Select a preparation, capture, export or scoring action")
    if (args.build or args.run) and not args.model_tag:
        parser.error("--model-tag is required for build/run reproducibility")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.score and not args.judge_tag:
        parser.error("--judge-tag is required for scoring")
    try:
        config, golden = load_manifest(args.manifest)
        if args.prepare or args.build or args.run:
            info = prepare(config, args.workspace, args.poem_limit)
            print("Matched corpora:", info["counts"], flush=True)
        if args.build or args.run:
            settings = experiment_settings(args.workspace)
        if args.build:
            build_indexes(config, args.workspace, settings, args.model_tag)
        failures = 0
        if args.run:
            ids = config["full_ids" if args.full else "subset_ids"]
            failures = capture(
                config,
                golden,
                args.workspace,
                settings,
                ids,
                args.model_tag,
                args.repeat,
            )
        if args.export_candidates:
            print(export_candidates(args.workspace, args.repeat))
        if args.score:
            from scripts.rag_scoring import score_run

            failures += score_run(
                config,
                args.workspace,
                args.repeat,
                args.references,
                args.judge_tag,
                args.score_name,
                args.allow_ai_references,
                args.reuse_relevancy,
            )
        if args.report:
            from scripts.rag_report import report_run

            report = report_run(
                args.workspace, args.repeat, args.score_name, args.report_output
            )
            print("Report recommendation status:", report["recommendation_status"])
        return 1 if failures else 0
    except ImportError as error:
        parser.exit(
            1, f"Install requirements-eval.txt in the evaluation venv: {error}\n"
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Evaluation setup error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
