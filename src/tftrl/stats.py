"""평균과 95% 신뢰구간 (t-분포 임계값 표 하드코딩: df 1–30, 그 이상은 정규 근사 1.96)."""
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
