import numpy as np

from outofsight.eval.stats import bootstrap_ci, bootstrap_diff_ci


def test_bootstrap_ci_brackets_mean():
    rng = np.random.default_rng(0)
    groups = [rng.random(100) < 0.7 for _ in range(3)]
    m, lo, hi = bootstrap_ci(groups, n_boot=500)
    assert lo <= m <= hi and 0.55 < m < 0.85 and hi - lo < 0.2


def test_constant_data_has_zero_width():
    m, lo, hi = bootstrap_ci([np.ones(10), np.ones(10)], n_boot=100)
    assert m == lo == hi == 1.0


def test_paired_difference_of_identical_variants_is_zero():
    rng = np.random.default_rng(1)
    a = [rng.random(50) for _ in range(3)]
    d, lo, hi = bootstrap_diff_ci(a, a, n_boot=500)
    assert abs(d) < 1e-12 and lo <= 0 <= hi
