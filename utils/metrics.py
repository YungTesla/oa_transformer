"""Statistical tests for experiment comparison."""
import numpy as np
from scipy import stats


def paired_t_test(scores_a: list[float], scores_b: list[float]) -> dict[str, float]:
    """Paired t-test over seeds. Returns t-statistic, p-value, and Cohen's d."""
    a = np.array(scores_a)
    b = np.array(scores_b)
    diff = a - b
    t_stat, p_value = stats.ttest_rel(a, b)
    d = diff.mean() / (diff.std(ddof=1) + 1e-10)
    return {"t_stat": t_stat, "p_value": p_value, "cohens_d": d}
