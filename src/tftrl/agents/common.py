"""에이전트 공용 도구: 에피소드 통계 집계."""
import math
from collections import deque

import numpy as np


class EpisodeTracker:
    """벡터 env의 (rewards, dones, infos)를 받아 최근 100판 통계를 낸다."""

    def __init__(self, n_envs: int, window: int = 100):
        self.returns = np.zeros(n_envs, dtype=np.float64)
        self.recent_returns: deque[float] = deque(maxlen=window)
        self.recent_placements: deque[int] = deque(maxlen=window)
        self.episodes = 0

    def update(self, rewards, dones, infos) -> None:
        self.returns += rewards
        for i in np.flatnonzero(dones):
            self.episodes += 1
            self.recent_returns.append(float(self.returns[i]))
            self.returns[i] = 0.0
            if "placement" in infos[i]:
                self.recent_placements.append(int(infos[i]["placement"]))

    def summary(self) -> dict:
        p = np.asarray(self.recent_placements)
        return {
            "episodes": self.episodes,
            "mean_return_100": float(np.mean(self.recent_returns)) if self.recent_returns else math.nan,
            "mean_placement_100": float(p.mean()) if p.size else math.nan,
            "top4_rate_100": float((p <= 4).mean()) if p.size else math.nan,
        }
