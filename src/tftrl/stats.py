"""평균과 95% 신뢰구간 (t-분포 임계값 표 하드코딩: df 1–30, 그 이상은 정규 근사 1.96)."""
import math

import numpy as np

# 양측 95% t 임계값, index = df
_T95 = [None, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def mean_ci(values, conf: float = 0.95) -> tuple[float, float]:
    """(평균, 신뢰구간 반폭). 표본 1개면 반폭 0. conf는 0.95만 지원."""
    if conf != 0.95:
        raise ValueError("only conf=0.95 is supported")
    x = np.asarray(values, dtype=float)
    n = len(x)
    mean = float(x.mean())
    if n < 2:
        return mean, 0.0
    df = n - 1
    t = _T95[df] if df <= 30 else 1.96
    return mean, float(t * x.std(ddof=1) / np.sqrt(n))


# ---------------------------------------------------------------- 검정 (scipy 없이: 정규화 불완전 베타 함수로 t 분포)
def _betacf(a: float, b: float, x: float) -> float:
    """정규화 불완전 베타의 연분수 (수정 Lentz 방법, Numerical Recipes 6.4)."""
    tiny, eps = 1e-300, 1e-15
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """정규화 불완전 베타 함수 I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_pvalue(t: float, df: float) -> float:
    """양측 p값 P(|T| ≥ |t|), T ~ t(df). df는 실수 가능(Welch)."""
    if not np.isfinite(t):
        return 0.0 if np.isinf(t) else float("nan")
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def t_ppf(q: float, df: float) -> float:
    """t(df) 분포의 q 분위수 (0.5 < q < 1, 이분법)."""
    target = 2.0 * (1.0 - q)  # 양측 꼬리 확률
    lo, hi = 0.0, 1.0
    while t_pvalue(hi, df) > target:
        hi *= 2.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_pvalue(mid, df) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def one_sample_t(values) -> dict:
    """평균이 0인지에 대한 t검정 (짝지은 차이용). half = 95% CI 반폭(mean_ci와 같은 규칙)."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    mean, half = mean_ci(x)
    if n < 2:
        return {"mean": mean, "half": half, "t": float("nan"), "df": 0, "p": float("nan"), "n": n}
    se = float(x.std(ddof=1) / np.sqrt(n))
    t = mean / se if se > 0 else (0.0 if mean == 0 else math.copysign(math.inf, mean))
    return {"mean": mean, "half": half, "t": t, "df": n - 1, "p": t_pvalue(t, n - 1), "n": n}


def welch_t(a, b) -> dict:
    """두 독립 표본(예: 설정별 시드 평균)의 Welch t검정. diff = mean(a) − mean(b), half = Welch df의 95% CI 반폭,
    d = Cohen's d (두 표본 분산의 평균으로 표준화)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("welch_t needs at least 2 values per group")
    return welch_from_stats(a.mean(), a.std(ddof=1), len(a), b.mean(), b.std(ddof=1), len(b))


def welch_from_stats(ma: float, sa: float, na: int, mb: float, sb: float, nb: int) -> dict:
    """welch_t와 같은 계산을 요약값(평균, 표준편차(ddof=1), 표본 수)으로."""
    va, vb = float(sa) ** 2, float(sb) ** 2
    diff = float(ma - mb)
    se2 = va / na + vb / nb
    sd = math.sqrt((va + vb) / 2.0)
    d = diff / sd if sd > 0 else float("nan")
    if se2 == 0:
        return {"diff": diff, "half": 0.0, "t": float("nan"), "df": float("nan"), "p": float("nan"), "d": d}
    t = diff / math.sqrt(se2)
    df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    return {"diff": diff, "half": t_ppf(0.975, df) * math.sqrt(se2), "t": t, "df": df, "p": t_pvalue(t, df), "d": d}


def holm(pvals) -> list[float]:
    """Holm–Bonferroni 보정 p값 (단조 보정, 1에서 자름). NaN은 그대로 두고 개수에서 뺀다."""
    p = [float(v) for v in pvals]
    idx = sorted((i for i, v in enumerate(p) if not math.isnan(v)), key=lambda i: p[i])
    m = len(idx)
    out = [float("nan")] * len(p)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out
