"""증강 15종(spec §5.6) — 효과 벡터 + 등급(실버/골드/프리즘) 배율.

수치는 등급 배율 전 기준치. 경제 증강의 골드 환산 가치(`econ_score`)는 18–20을 목표로 맞췄다.
"""
import math
from dataclasses import dataclass, field, fields, replace

import numpy as np

from tftrl import config


@dataclass(frozen=True)
class Augment:
    id: int
    name: str
    gold_now: int = 0
    xp_now: int = 0
    interest_cap_bonus: int = 0
    gold_per_round: float = 0
    components_now: int = 0
    carry_item_now: int = 0
    power_mult: float = 0
    enemy_mult: float = 0
    reroll_extra_copy_prob: float = 0
    line_power_mult: float = 0
    win_gold: float = 0
    lose_streak_gold: float = 0
    damage_taken_mult: float = 1.0
    level9_power_mult: float = 0
    free_rerolls: int = 0
    tags: frozenset[str] = field(default_factory=frozenset)


def _t(*names: str) -> frozenset[str]:
    return frozenset(names)


# tags: 성격(econ/combat/hybrid) + 라인 선호 태그(reroll/highvalue) + 특수(emblem: 시너지 단계 +1)
AUGMENTS: list[Augment] = [
    Augment(0, "목돈", gold_now=18, tags=_t("econ")),
    Augment(1, "급성장", xp_now=16, tags=_t("econ")),  # Task 6: 20 → 16 (시뮬레이터에선 XP가 골드보다 가치가 큼)
    Augment(2, "이자 확장", interest_cap_bonus=2, tags=_t("econ")),
    Augment(3, "금고", gold_per_round=1, tags=_t("econ")),
    Augment(4, "재료 꾸러미", components_now=2, tags=_t("combat")),
    Augment(5, "완성품", carry_item_now=1, tags=_t("combat")),
    Augment(6, "강화", power_mult=0.12, tags=_t("combat")),
    Augment(7, "약화", enemy_mult=0.10, tags=_t("combat")),
    Augment(8, "리롤 도우미", reroll_extra_copy_prob=0.5, tags=_t("combat", "reroll")),
    Augment(9, "상징", line_power_mult=0.15, tags=_t("combat", "emblem")),
    Augment(10, "전리품", win_gold=1, power_mult=0.05, tags=_t("econ", "combat", "hybrid")),
    Augment(11, "황금 아이템", components_now=1, gold_per_round=0.5, tags=_t("econ", "combat", "hybrid")),
    Augment(12, "패배의 미학", lose_streak_gold=2, damage_taken_mult=0.8, tags=_t("econ", "combat", "hybrid")),
    Augment(13, "큰 그림", xp_now=8, level9_power_mult=0.10, tags=_t("econ", "combat", "hybrid", "highvalue")),
    Augment(14, "리롤 뭉치", free_rerolls=10, tags=_t("econ", "reroll")),
]
AUGMENT_BY_NAME = {a.name: a for a in AUGMENTS}

_INT_FIELDS = ("gold_now", "xp_now", "interest_cap_bonus", "components_now", "carry_item_now", "free_rerolls")
_FLOAT_FIELDS = tuple(
    f.name for f in fields(Augment)
    if f.name not in _INT_FIELDS + ("id", "name", "tags", "damage_taken_mult")
)


def active_augments() -> list[Augment]:
    """제시 가능한 증강. `FREE_REROLL_AUG_ENABLED=False`면 리롤 뭉치를 뺀 14개."""
    if config.FREE_REROLL_AUG_ENABLED:
        return list(AUGMENTS)
    return [a for a in AUGMENTS if a.name != "리롤 뭉치"]


def tier_mult(tier: int) -> float:
    return config.AUG_TIER_MULT[tier] if config.AUG_TIERS_ENABLED else 1.0


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def scaled(aug: Augment, tier: int) -> Augment:
    """등급 배율을 적용한 증강. 정수 필드는 반올림 후 최소 1(원래 0이면 0)."""
    m = tier_mult(tier)
    changes: dict = {}
    for name in _INT_FIELDS:
        v = getattr(aug, name)
        changes[name] = max(1, _round_half_up(v * m)) if v else 0
    for name in _FLOAT_FIELDS:
        changes[name] = getattr(aug, name) * m
    changes["damage_taken_mult"] = 1 - (1 - aug.damage_taken_mult) * m
    return replace(aug, **changes)


def sample_tier_pattern(rng: np.random.Generator) -> tuple[int, int, int]:
    probs = np.array([p for _, p in config.AUG_TIER_PATTERNS])
    idx = int(np.searchsorted(np.cumsum(probs), rng.random() * probs.sum(), side="right"))
    return config.AUG_TIER_PATTERNS[min(idx, len(probs) - 1)][0]


# 골드 환산 계수: 2-1 이후 기대 잔여 라운드 ≈ 20 (매 라운드 수입), 연패/승리 골드는 그 절반(≈10라운드)에서 발생,
# 이자 상한 +1 ≈ 8골드, 무료 리롤 1회 = 리롤 비용 2골드.
def econ_score(aug: Augment) -> float:
    return (aug.gold_now + aug.xp_now + 20 * aug.gold_per_round + 8 * aug.interest_cap_bonus
            + 10 * aug.lose_streak_gold + 10 * aug.win_gold + 2 * aug.free_rerolls)


def combat_score(aug: Augment) -> float:
    return (100 * (aug.power_mult + aug.enemy_mult + aug.line_power_mult + aug.level9_power_mult)
            + 10 * aug.components_now + 25 * aug.carry_item_now + 30 * aug.reroll_extra_copy_prob
            + 30 * (1 - aug.damage_taken_mult))
