# Experiment 2: RAGAS and chunk sizes

Owner: Dado. Implementation target: `scripts/evaluate_rag.py`.
Configuration: [`data/evaluation/rag_benchmark.json`](../data/evaluation/rag_benchmark.json).

## Stage 1 decisions

- Compare `standard`, `hyde`, `evaluator` on 2/4/8-line chunks: **9 configurations**.
- Use the existing corpus, indexer and `Retriever.retrieve()` from Matei;
  do not implement competing retrieval strategies. Keep `top_k=3` and pass
  each prompt's line count, rhyme scheme and syllable target as form filters.
- Start with Golden IDs **1, 3, 10, 13, 17** (love, rain, autumn, winter, sea):
  45 retrieval cases. The full run uses all 50 IDs: 450 cases per repetition.
  The original Golden Dataset remains unchanged.
- Chunk size and requested output length are different variables: keep the
  request unchanged across sizes and record every filter relaxation.
- Build each size's index from scratch in its own experiment folder. For a fair
  comparison, use the same eligible poem IDs for all sizes (their intersection),
  retaining all available chunks for those poems. Hash the resulting corpora,
  record counts and exclusions, and do not overwrite Matei's indexes/BM25 files.
  Open one size at a time and close it before the next to limit memory use.

## Metrics and references

Proposed compatibility target: **RAGAS 0.3.8**, whose documented API includes:

| Report column | RAGAS metric | Inputs |
|---|---|---|
| Context Precision (poem IDs) | `IDBasedContextPrecision` | retrieved and reference poem IDs |
| Context Recall (poem IDs) | `IDBasedContextRecall` | retrieved and reference poem IDs |
| Context Relevancy | `ContextRelevance` | user input and retrieved text, judged by an LLM |

Precision/recall are explicitly **poem-level**, not chunk-level scores. Chunk
IDs differ between sizes; comparing them directly would make the experiment
inconsistent. Use `result.hits[*].stanza.poem_id`, deduplicated in rank order.
Save chunk IDs and texts too. A relevant poem does not imply every fragment is
relevant: Context Relevancy judges the actual returned text and complements the
coarser ID metrics. Do not present these as interchangeable measures.

The current Golden Dataset contains requests/constraints, not relevant-source
annotations. `reference_annotations` therefore starts as `pending`, not as an
empty relevant set. Before reference-based scoring, annotate relevant poem IDs
for each query, with a reviewer name and rationale. Judge thematic/mood usefulness
for writing new lyrics; assess formal constraints separately.

Collect candidates from all nine configurations, review them without strategy
labels, and freeze the references before scoring. Include independently selected
corpus candidates to reduce retrieval-pool bias. Track reviewed negative IDs as
well as positive IDs. If a returned poem is unjudged, request annotation rather
than silently treating it as irrelevant. Recall is relative to the annotated
reference pool, not exhaustive recall over every relevant poem in the corpus.
Expand annotations to all 50 queries before publishing full recall results.

Initial local judge: the existing chat model exposed as `lmusic-chat`, temperature
0. Record its actual model/version and quantization. Using the same model for
retrieval and judging is a potential bias; check a sample against human labels
and identify shared-model runs in the report. Never reuse the Evaluator strategy's
own grades as its benchmark score. RAGAS prompts were designed for QA; document
this domain limitation for creative lyric requests.

Metric imports, dependencies and LM Studio compatibility must be smoke-tested in
Stage 3 before treating the proposed RAGAS version as validated. Use a separate
evaluation virtual environment; the main and RAG requirements conflict on NumPy.
Do not install new dependencies into the existing environment during Stage 1.

## Run and reporting rules

Save raw retrieval results separately from scoring: golden ID, strategy, size,
rank, chunk/poem IDs, text, trace, latency, filter level, LLM calls and fallback.
Record corpus hashes, code revision, model identifiers and metric versions.
Errors/timeouts are recorded as failures; undefined scores are null, never zero
or invented values. Explicitly report no-result rate and successful-case counts.

For stochastic HyDE, use repeated full runs if practical and report variation.
Separate cold-start loading/indexing from retrieval latency. Use the same queries,
references, models and retrieval parameters across all nine configurations.
Choose the winner primarily by judged context relevancy, using precision/recall,
failures, latency and variation to explain trade-offs. Do not select a production
winner from the five-query development subset alone.

## Next stages

2. Implement retrieval capture/resume and the annotation workflow.
3. Integrate the selected RAGAS metrics, add tests and run the subset.
4. Complete reference review, run the full matrix and publish the comparison.

Stage 1 prepares the protocol and manifest only: no benchmark scores or winning
configuration have been produced yet.

Sources: RAGAS 0.3.8 documentation for
[precision](https://docs.ragas.io/en/v0.3.8/concepts/metrics/available_metrics/context_precision/),
[recall](https://docs.ragas.io/en/v0.3.8/concepts/metrics/available_metrics/context_recall/)
and [context relevance](https://docs.ragas.io/en/v0.3.8/concepts/metrics/available_metrics/nvidia_metrics/).
