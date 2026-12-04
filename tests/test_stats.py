import numpy as np
import pytest

from tftrl.stats import mean_ci


def test_mean_ci_small_sample_uses_t_table():
    vals = [1, 2, 3, 4, 5]
    mean, hw = mean_ci(vals)
    assert mean == 3.0
    assert hw == pytest.approx(2.776 * np.std(vals, ddof=1) / np.sqrt(5))


def test_mean_ci_large_sample_uses_normal():
    vals = list(range(100))
    _, hw = mean_ci(vals)
    assert hw == pytest.approx(1.96 * np.std(vals, ddof=1) / np.sqrt(100))


def test_mean_ci_single_value_has_zero_width():
    assert mean_ci([4]) == (4.0, 0.0)
