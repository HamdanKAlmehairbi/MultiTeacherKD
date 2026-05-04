import math

import numpy as np

from scripts.compare_runs import paired_stats, mean_ci


def test_paired_stats_simple():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([1.5, 2.6, 3.4, 4.5, 5.5])
    res = paired_stats(a, b)
    assert "t_p" in res and "wilcoxon_p" in res
    assert res["t_p"] < 0.05
    assert res["wilcoxon_p"] < 0.10


def test_mean_ci_returns_finite():
    xs = np.array([35.0, 36.0, 34.5, 35.7, 36.2])
    m, lo, hi = mean_ci(xs)
    assert lo < m < hi
    assert math.isfinite(lo) and math.isfinite(hi)
