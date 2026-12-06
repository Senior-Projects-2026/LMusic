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

Validated compatibility target: **RAGAS 0.3.8**, whose documented API includes:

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

Use a separate evaluation virtual environment; the main and RAG requirements
conflict on NumPy. Stage 3 validated the metric imports and LM Studio adapter.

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

## Stage 2 commands (retrieval capture only)

Run from the repository root in an environment with `requirements-rag.txt`.
The default workspace is `data/raw/rag_evaluation/` (ignored by Git). Preparation
is offline and leaves the original corpora unchanged:

```powershell
python scripts/evaluate_rag.py --prepare
```

With BGE-M3 and the chat model loaded in LM Studio as `lmusic-embed` and
`lmusic-chat`, build the three complete indexes. This embeds the matched corpus
and can take substantial time; it is not part of the quick unit tests.
Replace the example tag if your actual model builds differ:

```powershell
python scripts/evaluate_rag.py --build --model-tag "BGE-M3 Q8_0; Qwen2.5-7B-Instruct Q4_K_M"
python scripts/evaluate_rag.py --run --model-tag "BGE-M3 Q8_0; Qwen2.5-7B-Instruct Q4_K_M"
python scripts/evaluate_rag.py --export-candidates
```

`--run` defaults to the five-query subset. Successful cases are skipped when the
same command is repeated; failed cases are retried. Fallbacks and empty retrievals
remain visible in the trace and are not benchmark scores. `--full` selects all
50 requests; use another `--repeat` number when changing subset/full selection.
Use a new workspace when inputs, code revision or model settings change. Index
builds are reused only with matching metadata; unfinished builds require a fresh
workspace. The model tag is caller-supplied provenance, not model auto-detection.

Results are in `runs/repeat_1/cases/`, with run metadata alongside them. The
`candidates.unreviewed.json` packet pools retrieved poems across strategies and
sizes without exposing strategy/rank labels. Copy it for review; re-exporting
will refuse to overwrite an existing packet. It is not a reviewed reference set:
reviewers must inspect the full source where needed, add independent candidates,
and record positive/negative decisions before reference-based scoring.

Offline capture/resume checks:

```powershell
python -m pytest tests/test_rag_evaluation.py -v
```

Stage 2 has validated preparation and capture/resume using simulated retrieval.
It has not built full indexes, run the 45 real retrieval cases, or computed RAGAS
scores yet. Those practical subset checks follow in Stage 3.

## Stage 3: install and score

Use Python 3.12 (tested) or a compatible environment. Do not install the main
`requirements.txt` in this evaluation venv. The environment and artifacts below
are ignored by Git:

```powershell
python -m venv data/raw/rag-eval-venv
.\data\raw\rag-eval-venv\Scripts\Activate.ps1
python -m pip install -r requirements-eval.txt
python -m pip check
```

For a quick real development run, limit the matched corpus to the same six
deterministically selected poems at every chunk size. Keep LM Studio running
with both model identifiers configured:

```powershell
python scripts/evaluate_rag.py --prepare --poem-limit 6 --workspace data/raw/rag_eval_stage3
python scripts/evaluate_rag.py --build --run --poem-limit 6 --workspace data/raw/rag_eval_stage3 --model-tag "BGE-M3 Q8_0; Qwen2.5-7B-Instruct Q4_K_M"
python scripts/evaluate_rag.py --score --workspace data/raw/rag_eval_stage3 --judge-tag "Qwen2.5-7B-Instruct Q4_K_M" --score-name stage3
```

Without reviewed references, scoring computes Context Relevancy only;
Precision/Recall stay null with `references_pending`. To enable them, export
the candidates as described above, copy the packet to a separate file, and
review every candidate: set `relevant` to true/false, provide `reviewer` and
`rationale`, and set the packet's top-level `status` to `reviewed`. These are
human labels, not the Evaluator strategy's grades. Include independent positive
sources in the same format as needed. All reference poems must belong to this
workspace's matched corpus. The runtime packet is the scoring input; the manifest's
pending entries are just the initial annotation checklist.

```powershell
python scripts/evaluate_rag.py --score --workspace data/raw/rag_eval_stage3 --references data/raw/rag_eval_stage3/runs/repeat_1/candidates.reviewed.json --judge-tag "Qwen2.5-7B-Instruct Q4_K_M" --score-name reviewed
```

Use a new score name after changing references/judge settings. Results are saved
under `runs/repeat_1/scores/<score-name>/`, separately from retrievals. Successful
scores resume without new judge calls; metric errors are retried. Invalid/NaN
scores and unavailable references remain null with explicit statuses. Recall on
an empty retrieval can be zero when positive references exist; other undefined
empty-context scores stay null. Report coverage/no-context rates alongside means.

Validation: **27 tests passed**, including actual RAGAS ID-metric calculations
on controlled examples. The real development run completed all **45 retrieval
cases**, with no fallback. Context Relevancy scored **41**; **4** had no contexts.
Precision/Recall remain pending human labels. These results validate execution,
not a production winner. Summary: [`stage3_validation.json`](../data/evaluation/stage3_validation.json).
Raw artifacts are local under `data/raw/rag_eval_stage3/`.

```powershell
python -m pytest tests/test_rag_evaluation.py tests/test_rag_scoring.py tests/test_ragas_metrics.py -v
```

For the full experiment, use a new workspace without `--poem-limit`, complete
reference review, and capture all 50 queries with `--full`. That run and the
comparison report belong to Stage 4. No production configuration is selected yet.

## Stage 4: full run and comparison report

The full matched corpus has 2,430 poems and 64,761 / 32,225 / 15,504 chunks
for sizes 2 / 4 / 8. This is substantially slower to index than the development
sample. Do not mix the two scopes when interpreting results.

With both LM Studio models loaded, run these steps in order. Each command must
finish successfully before starting the next:

```powershell
python scripts/evaluate_rag.py --prepare --workspace data/raw/rag_eval_full
python scripts/evaluate_rag.py --build --run --full --workspace data/raw/rag_eval_full --model-tag "BGE-M3 Q8_0; Qwen2.5-7B-Instruct Q4_K_M"
python scripts/evaluate_rag.py --export-candidates --workspace data/raw/rag_eval_full
```

Review the candidate packet and save a separate `candidates.reviewed.json`, as
explained in Stage 3. References must include reviewed negative candidates too;
unjudged retrieved poems are not automatically counted as wrong. If every
reviewed candidate is negative, precision can be zero, but recall has no positive
denominator and remains undefined.

```powershell
python scripts/evaluate_rag.py --score --workspace data/raw/rag_eval_full --references data/raw/rag_eval_full/runs/repeat_1/candidates.reviewed.json --judge-tag "Qwen2.5-7B-Instruct Q4_K_M" --score-name reviewed
python scripts/evaluate_rag.py --report --workspace data/raw/rag_eval_full --score-name reviewed --report-output results/experiment2
```

Reporting writes `comparison.csv`, `comparison.md` and `summary.json`. These
include all nine configurations, score denominators/statuses, missing/error
cases, empty-return rates, fallback counts, p50/p95 latency and LLM calls.
Golden requests may leave line count, rhyme or syllable targets unspecified;
the corresponding retrieval filters are omitted rather than invented.
Only captured cases enter score means: nulls are not converted to zero.
`relevance_utility` is a separately named composite dividing summed relevance by
successful retrieval cases, including empty returns as providing no context.
When retrieval and relevancy coverage are complete for every configuration, the
report also identifies an **observed Context Relevancy leader**, with latency as
a tie-breaker. This is separate from the complete-metric recommendation below;
missing Precision/Recall do not hide the observed relevancy ranking.

A provisional recommendation is allowed only for a complete full-corpus,
50-query matrix with reviewed references, no retrieval failures/fallbacks, and
no missing required metric judgments. Selection uses relevance utility, then
recall, precision and p50 latency as tie-breakers. Judge calibration and repeated
runs remain necessary before presenting it as a final production decision.

The committed [`experiment2_development`](../results/experiment2_development/comparison.md)
report contains the actual five-query/six-poem smoke results. It deliberately
has no winner and is **not the full experiment**. The completed full capture
contains 450 successful retrievals. The
[`direct-assistant AI-reference report`](../results/experiment2_assistant_ai_references/comparison.md)
contains all three metrics using 894 AI-labeled query/poem pairs; their decisions
and rationales are saved in `references.ai.json` beside the report. Evaluator with
8-line chunks has the highest observed scores on all three metrics. One HyDE
8-line retrieval fell back to standard search, so the strict no-fallback
recommendation gate remains closed. This does not hide the measured comparison.

Sources: RAGAS 0.3.8 documentation for
[precision](https://docs.ragas.io/en/v0.3.8/concepts/metrics/available_metrics/context_precision/),
[recall](https://docs.ragas.io/en/v0.3.8/concepts/metrics/available_metrics/context_recall/)
and [context relevance](https://docs.ragas.io/en/v0.3.8/concepts/metrics/available_metrics/nvidia_metrics/).

## AI reference option

Human annotation is optional. To create AI labels for the pooled candidates,
keep the original packet and use a separate output:

```powershell
python scripts/label_rag_references.py --input data/raw/rag_eval_full/runs/repeat_1/candidates.unreviewed.json --output data/raw/rag_eval_full/runs/repeat_1/candidates.ai_labeled.json --model-tag "Qwen2.5-7B-Instruct Q4_K_M" --batch-size 4
```

The script resumes saved batches. It sets `reviewer` to `AI`, includes
a rationale for every decision, and retains `human_validated: false`.
It judges thematic usefulness of the supplied excerpts, independently of
retrieval strategy and rank. These are AI references, not human-validated gold;
recall is relative to the pooled poems, not the entire corpus.

```powershell
python scripts/evaluate_rag.py --score --workspace data/raw/rag_eval_full --references data/raw/rag_eval_full/runs/repeat_1/candidates.ai_labeled.json --allow-ai-references --judge-tag "Qwen2.5-7B-Instruct Q4_K_M" --score-name ai_references --reuse-relevancy corrected_capture
python scripts/evaluate_rag.py --report --workspace data/raw/rag_eval_full --score-name ai_references --report-output results/experiment2_ai_references
```

`--reuse-relevancy` is optional and requires an existing score set with matching
cases, capture, judge and RAGAS version. It avoids repeating those model calls;
Precision/Recall are recalculated using the new reference file. Reports identify
AI references explicitly. Sharing the model between labeling and judging can
produce correlated errors; the recommendation remains provisional.

The current direct-assistant annotations are separate from that local-Qwen
script output: `results/experiment2_assistant_ai_references/references.ai.json`.
All 894 pairs were read and labeled directly by the conversation assistant,
with `reviewer: AI`. Annotation metadata records the method. Precision/Recall
use these labels; Context Relevancy retains the original Qwen judge scores.
The earlier Qwen-reference report remains under `results/experiment2_ai_references/`.
