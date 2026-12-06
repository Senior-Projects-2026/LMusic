# Experiment 2 comparison

Scope: **matched_full_corpus**; queries: 50.
Reference labels: **ai_labeled**.

| Strategy | Lines | Captured/expected | Errors | Fallbacks | Precision (n) | Recall (n) | Relevancy (n) | Empty | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| standard | 2 | 50/50 | 0 | 0 | 0.460 (50) | 0.140 (50) | 0.690 (50) | 0 | 4269.5 |
| standard | 4 | 50/50 | 0 | 0 | 0.600 (50) | 0.191 (50) | 0.645 (50) | 0 | 1284.0 |
| standard | 8 | 50/50 | 0 | 0 | 0.553 (50) | 0.178 (50) | 0.720 (50) | 0 | 1504.0 |
| hyde | 2 | 50/50 | 0 | 0 | 0.547 (50) | 0.184 (50) | 0.685 (50) | 0 | 12840.0 |
| hyde | 4 | 50/50 | 0 | 0 | 0.533 (50) | 0.162 (50) | 0.570 (50) | 0 | 4007.0 |
| hyde | 8 | 50/50 | 0 | 1 | 0.540 (50) | 0.164 (50) | 0.685 (50) | 0 | 3675.0 |
| evaluator | 2 | 50/50 | 0 | 0 | 0.640 (50) | 0.189 (50) | 0.795 (50) | 0 | 12529.0 |
| evaluator | 4 | 50/50 | 0 | 0 | 0.663 (50) | 0.199 (50) | 0.655 (50) | 0 | 4179.0 |
| evaluator | 8 | 50/50 | 0 | 0 | 0.710 (50) | 0.212 (50) | 0.810 (50) | 0 | 4452.0 |

Observed leader on Context Relevancy utility: **evaluator + 8 lines** (0.810). Single-run result; see reference provenance and limitations below.

Recommendation: **not_ready**.

- Precision/recall use AI-labeled pooled excerpts at poem level, not human-validated gold.
- Metric means exclude nulls; see counts and statuses for coverage.
- Relevance utility separately accounts for empty returns.
- One run/shared model cannot establish a final production winner.
- AI labeling and relevancy judging use the same local model; their errors may be correlated.
- 1 retrieval(s) used a fallback strategy. The strict recommendation gate requires none; observed scores remain available.
