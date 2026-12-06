# Experiment 2 comparison

Scope: **matched_full_corpus**; queries: 50.

| Strategy | Lines | Captured/expected | Errors | Precision (n) | Recall (n) | Relevancy (n) | Empty | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| standard | 2 | 50/50 | 0 | pending/undefined (0) | pending/undefined (0) | 0.690 (50) | 0 | 4269.5 |
| standard | 4 | 50/50 | 0 | pending/undefined (0) | pending/undefined (0) | 0.645 (50) | 0 | 1284.0 |
| standard | 8 | 50/50 | 0 | pending/undefined (0) | pending/undefined (0) | 0.720 (50) | 0 | 1504.0 |
| hyde | 2 | 50/50 | 0 | pending/undefined (0) | pending/undefined (0) | 0.685 (50) | 0 | 12840.0 |
| hyde | 4 | 50/50 | 0 | pending/undefined (0) | pending/undefined (0) | 0.570 (50) | 0 | 4007.0 |
| hyde | 8 | 50/50 | 0 | pending/undefined (0) | pending/undefined (0) | 0.685 (50) | 0 | 3675.0 |
| evaluator | 2 | 50/50 | 0 | pending/undefined (0) | pending/undefined (0) | 0.795 (50) | 0 | 12529.0 |
| evaluator | 4 | 50/50 | 0 | pending/undefined (0) | pending/undefined (0) | 0.655 (50) | 0 | 4179.0 |
| evaluator | 8 | 50/50 | 0 | pending/undefined (0) | pending/undefined (0) | 0.810 (50) | 0 | 4452.0 |

Observed leader on Context Relevancy utility: **evaluator + 8 lines** (0.810). This excludes any claim of complete precision/recall validation.

Recommendation: **not_ready**.

- Precision/recall are poem-level and relative to reviewed reference pool.
- Metric means exclude nulls; see counts and statuses for coverage.
- Relevance utility separately accounts for empty returns.
- One run/shared model cannot establish a final production winner.
