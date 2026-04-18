# Results

Aggregated metrics and paired tests from the MLflow runs of each experiment
in `configs/`.

| File | Paper |
|------|-------|
| `main_metrics.csv` | Table 1 — numeric cells |
| `main_tests.csv` | Table 1 significance markers + appendix `pairwise_details` |
| `k_ablation_metrics.csv` | Figure 2 (no `_tests`: no significance claim for k) |
| `mask_ablation_metrics.csv` | Table 3 — numeric cells |
| `mask_ablation_tests.csv` | Table 3 `p_t` column |
| `capacity_ablation_metrics.csv` | Table 4 — numeric cells |
| `capacity_ablation_tests.csv` | Table 4 `p_t` column + asterisks |

Naming: `<experiment>_metrics.csv` = mean ± std per config; `<experiment>_tests.csv` = paired *t*-test + Cohen's *d* (the paper's statistical protocol). CSVs also contain Wilcoxon and Shapiro-Wilk columns computed during analysis; these are not cited in the paper.
