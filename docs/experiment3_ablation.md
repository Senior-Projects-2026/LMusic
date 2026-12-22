# Experiment 3 · Do the lyrics meet the requested constraints?

We tested Llama-3.2-3B-Instruct on the same [50 prompts](../data/golden_dataset.json).
C2–C5 used up to four ReAct attempts with MCP checks. C3 and C5 shared three
[cached examples](../results/exp3_rag_contexts_cache.json) per prompt from the
evaluator retriever with eight-line chunks.

## Results

A full pass requires every requested line count, syllable count and rhyme to match.
The ±1 column allows one syllable of error per line on the same outputs.

| Run | Configuration | Full pass (exact) | Full pass (±1) | Exact syllables per line | Matching rhyme pairs |
|---|---|---:|---:|---:|---:|
| C0 | Base | 6% | 6% | 17.91% | 3.96% |
| C1 | QLoRA | 8% | 12% | 30.61% | 21.21% |
| C2 | Base + MCP | 6% | 10% | 32.20% | 13.13% |
| C3 | Base + RAG + MCP | 6% | 8% | 33.17% | 26.21% |
| C4 | QLoRA + MCP | **10%** | 10% | **40.40%** | 20.62% |
| C5 | QLoRA + RAG + MCP | 8% | 12% | 25.62% | **31.31%** |

C4 passed 5 of 50 prompts, two more than the baseline. Two prompts had no formal
constraints and passed automatically in every run. Adding retrieval to C4 improved
rhyme accuracy but reduced syllable accuracy.

## Where refinement fell short

Refinement reduced the penalty in 102 of 200 cases without increasing the strict
pass rate in any run. In C5, 23 of 50 final attempts repeated the previous stanza
and still failed.

Of 482 failed rhyme pairs, 315 had different phonetic endings. RoLEX could not
resolve at least one ending in the other 167 (34.65%), so their rhyme remains uncertain.

[Comparison chart](../results/figures/exp3_comparison.png) ·
[Attempts 1–4](../results/figures/exp3_iterations.png) ·
[Examples](../results/experiment3_summary.md#selected-examples) ·
[Full CSV](../results/experiment3_summary.csv)

To rebuild the [report](../results/experiment3_summary.md) from saved outputs,
set up [RoLEX](rhyme_checker_design.md) and run `python scripts/analyze_experiment3.py --report`.
