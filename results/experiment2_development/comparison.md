# Experiment 2 comparison

Scope: **development_corpus**; queries: 5.

| Strategy | Lines | Captured/expected | Precision (n) | Recall (n) | Relevancy (n) | Empty | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| standard | 2 | 5/5 | pending/undefined (0) | pending/undefined (0) | 0.400 (5) | 0 | 56 |
| standard | 4 | 5/5 | pending/undefined (0) | pending/undefined (0) | 0.300 (5) | 0 | 36 |
| standard | 8 | 5/5 | pending/undefined (0) | pending/undefined (0) | 0.150 (5) | 0 | 31 |
| hyde | 2 | 5/5 | pending/undefined (0) | pending/undefined (0) | 0.350 (5) | 0 | 2816 |
| hyde | 4 | 5/5 | pending/undefined (0) | pending/undefined (0) | 0.200 (5) | 0 | 3022 |
| hyde | 8 | 5/5 | pending/undefined (0) | pending/undefined (0) | 0.250 (5) | 0 | 2293 |
| evaluator | 2 | 5/5 | pending/undefined (0) | pending/undefined (0) | 0.500 (4) | 1 | 4650 |
| evaluator | 4 | 5/5 | pending/undefined (0) | pending/undefined (0) | 0.312 (4) | 1 | 2590 |
| evaluator | 8 | 5/5 | pending/undefined (0) | pending/undefined (0) | 0.333 (3) | 2 | 4492 |

Recommendation: **not_ready**.

- Precision/recall are poem-level and relative to reviewed reference pool.
- Metric means exclude nulls; see counts and statuses for coverage.
- Relevance utility separately accounts for empty returns.
- One run/shared model cannot establish a final production winner.
