# Experiment 2 comparison

Scope: **matched_full_corpus**; queries: 50.
Reference labels: **ai_labeled**.

| Strategy | Lines | Captured/expected | Errors | Fallbacks | Precision (n) | Recall (n) | Relevancy (n) | Empty | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| standard | 2 | 50/50 | 0 | 0 | 0.480 (50) | 0.184 (50) | 0.690 (50) | 0 | 4269.5 |
| standard | 4 | 50/50 | 0 | 0 | 0.413 (50) | 0.151 (50) | 0.645 (50) | 0 | 1284.0 |
| standard | 8 | 50/50 | 0 | 0 | 0.627 (50) | 0.247 (50) | 0.720 (50) | 0 | 1504.0 |
| hyde | 2 | 50/50 | 0 | 0 | 0.453 (50) | 0.181 (50) | 0.685 (50) | 0 | 12840.0 |
| hyde | 4 | 50/50 | 0 | 0 | 0.340 (50) | 0.123 (50) | 0.570 (50) | 0 | 4007.0 |
| hyde | 8 | 50/50 | 0 | 1 | 0.507 (50) | 0.197 (50) | 0.685 (50) | 0 | 3675.0 |
| evaluator | 2 | 50/50 | 0 | 0 | 0.677 (50) | 0.263 (50) | 0.795 (50) | 0 | 12529.0 |
| evaluator | 4 | 50/50 | 0 | 0 | 0.497 (50) | 0.167 (50) | 0.655 (50) | 0 | 4179.0 |
| evaluator | 8 | 50/50 | 0 | 0 | 0.773 (50) | 0.282 (50) | 0.810 (50) | 0 | 4452.0 |

Observed leader on Context Relevancy utility: **evaluator + 8 lines** (0.810). Single-run result; see reference provenance and limitations below.

Recommendation: **not_ready**.

- Precision/recall use AI-labeled pooled excerpts at poem level, not human-validated gold.
- Metric means exclude nulls; see counts and statuses for coverage.
- Relevance utility separately accounts for empty returns.
- One run/shared model cannot establish a final production winner.
- AI reference decisions are not human-validated; labeling and judging errors may be correlated.
- Reference labeler: Codex assistant (direct review). Context Relevancy judge: Qwen2.5-7B-Instruct Q4_K_M.
- 1 retrieval(s) used a fallback strategy. The strict recommendation gate requires none; observed scores remain available.
