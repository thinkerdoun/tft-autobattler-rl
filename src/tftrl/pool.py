"""공유 기물 풀과 상점 추첨, 랜덤 재료 추첨."""
from bisect import bisect_right
from itertools import accumulate

import numpy as np

from tftrl import config
from tftrl.items import Component
from tftrl.units import UNITS

_CUM_ODDS = {lvl: list(accumulate(v)) for lvl, v in config.SHOP_ODDS.items()}


class UnitPool:
    """로비 전체가 공유하는 기물 풀. 상점에 보이는 기물은 구매(`take`) 전까지 풀에 남아 있다."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.remaining = np.array([config.POOL_SIZE[u.cost] for u in UNITS], dtype=np.int64)

    def roll_shop(self, level: int) -> list[int]:
        """상점 SHOP_SLOTS칸의 unit id. -1 = 구매 불가 빈칸(희석된 "모델링하지 않은 기물" 또는 풀 고갈)."""
        cum = _CUM_ODDS[level]
        draws = self.rng.random((config.SHOP_SLOTS, 3)).tolist()
        shop = []
        for r_cost, r_dilute, r_unit in draws:
            cost = min(bisect_right(cum, r_cost * cum[-1]), 4) + 1
            if config.SHOP_DILUTION_ENABLED and r_dilute >= config.UNITS_PER_COST / config.N_DISTINCT[cost]:
                shop.append(-1)
                continue
            lo = (cost - 1) * config.UNITS_PER_COST
            rem = list(accumulate(self.remaining[lo:lo + config.UNITS_PER_COST].tolist()))
            if rem[-1] == 0:
                shop.append(-1)
                continue
            shop.append(lo + bisect_right(rem, r_unit * rem[-1]))
        return shop

    def take(self, uid: int) -> None:
        if self.remaining[uid] <= 0:
            raise ValueError(f"unit {uid} exhausted in pool")
        self.remaining[uid] -= 1

    def give_back(self, uid: int, n: int) -> None:
        self.remaining[uid] += n


_COMPONENTS = list(Component)
_CUM_COMP = list(accumulate(config.COMPONENT_WEIGHTS[c.name] for c in _COMPONENTS))


def sample_component(rng: np.random.Generator) -> Component:
    """랜덤 재료 1개 (AD:AP:방어 = 3:2:3). PvE 드랍·회전초밥·증강 재료 모두 이것을 쓴다."""
    idx = bisect_right(_CUM_COMP, rng.random() * _CUM_COMP[-1])
    return _COMPONENTS[min(idx, len(_COMPONENTS) - 1)]
