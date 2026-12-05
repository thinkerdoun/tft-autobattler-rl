import numpy as np
import pytest

import math

from tftrl.stats import _T95, betainc, holm, mean_ci, one_sample_t, t_ppf, t_pvalue, welch_t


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


@pytest.mark.parametrize("t", [0.1, 0.5, 1.0, 2.0, 5.0, 30.0])
def test_t_pvalue_closed_forms(t):
    """df=1(코시): p = 1 − 2·atan(t)/π, df=2: p = 1 − t/√(2+t²) — 정확한 식과 1e-10까지 일치."""
    assert t_pvalue(t, 1) == pytest.approx(1 - 2 * math.atan(t) / math.pi, abs=1e-10)
    assert t_pvalue(t, 2) == pytest.approx(1 - t / math.sqrt(2 + t * t), abs=1e-10)


def test_t_pvalue_matches_t_table():
    """mean_ci의 95% 임계값 표(소수 셋째 자리)에서 양측 p = 0.05, 큰 df는 정규 분포 1.959964."""
    for df in range(1, 31):
        assert t_pvalue(_T95[df], df) == pytest.approx(0.05, abs=2e-4), df
        assert t_ppf(0.975, df) == pytest.approx(_T95[df], abs=6e-4), df
    assert t_pvalue(1.959964, 1e7) == pytest.approx(0.05, abs=1e-6)
    assert t_pvalue(0.0, 5) == pytest.approx(1.0)


def test_t_pvalue_reference_values():
    """표준 t분포 값(R: 2*pt(-2, 10) = 0.07338803)과 정수 모수 불완전 베타(이항 꼬리 합)."""
    assert t_pvalue(2.0, 10) == pytest.approx(0.07338803, abs=1e-7)
    assert t_pvalue(-2.0, 10) == pytest.approx(0.07338803, abs=1e-7)
    assert betainc(2.0, 3.0, 0.4) == pytest.approx(0.5248, abs=1e-12)  # 정수 모수: 이항 합으로 계산한 값


def test_welch_t_known_example():
    """a=[1,2,3,4,5], b=[2,4,6]: 차이 −1, se² = 2.5/5 + 4/3, Welch–Satterthwaite df, Cohen's d."""
    r = welch_t([1, 2, 3, 4, 5], [2, 4, 6])
    se2 = 0.5 + 4 / 3
    df = se2 ** 2 / (0.5 ** 2 / 4 + (4 / 3) ** 2 / 2)
    assert r["diff"] == pytest.approx(-1.0)
    assert r["t"] == pytest.approx(-1 / math.sqrt(se2))
    assert r["df"] == pytest.approx(df)
    assert r["p"] == pytest.approx(t_pvalue(1 / math.sqrt(se2), df))
    assert r["half"] == pytest.approx(t_ppf(0.975, df) * math.sqrt(se2))
    assert r["d"] == pytest.approx(-1 / math.sqrt((2.5 + 4) / 2))


def test_one_sample_t_and_holm():
    r = one_sample_t([1.0, 2.0, 3.0])
    assert (r["mean"], r["half"]) == pytest.approx(mean_ci([1.0, 2.0, 3.0]))
    assert r["t"] == pytest.approx(2 / (1 / math.sqrt(3)))
    assert r["p"] == pytest.approx(t_pvalue(2 * math.sqrt(3), 2))
    # Holm: 정렬 p (0.01, 0.02, 0.04) × (3, 2, 1) = 0.03, 0.04, 0.04(단조), NaN은 개수에서 제외
    assert holm([0.04, 0.01, float("nan"), 0.02]) == pytest.approx([0.04, 0.03, float("nan"), 0.04], nan_ok=True)
