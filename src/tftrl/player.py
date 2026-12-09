"""플레이어 상태와 경제 연산: 수입·이자·연속 보너스, XP·레벨, 상점 자동 구매·판매, 리롤, 증강 적용."""
from dataclasses import dataclass, field

import numpy as np

from tftrl import config
from tftrl.augments import Augment, scaled
from tftrl.items import Component, Item
from tftrl.pool import UnitPool, sample_component
from tftrl.units import UNITS, Role, star_of, unit_base_power, unit_id


@dataclass
class PlayerState:
    pid: int
    hp: int = config.START_HP
    gold: int = 0
    level: int = config.START_LEVEL
    xp: int = 0
    streak: int = 0  # 양수 연승, 음수 연패
    copies: np.ndarray = field(default_factory=lambda: np.zeros(len(UNITS), dtype=np.int64))
    components: list[Component] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)
    augments: list[tuple[Augment, int]] = field(default_factory=list)  # (등급 반영 증강, 등급)
    free_rerolls: int = 0
    line: int = 0  # kind*2 + dmg (kind 0 리롤/1 4코/2 고밸류, dmg 0 AD/1 AP)
    loss_mode: bool = False
    alive: bool = True
    fractional_gold: float = 0.0
    power_noise: float = 1.0


# ---------------------------------------------------------------- 라인
def _line_targets(kind: int, dmg: int) -> list[int]:
    carry = Role.AP_CARRY if dmg else Role.AD_CARRY
    bruiser = Role.AP_BRUISER if dmg else Role.AD_BRUISER
    if kind == 0:
        return [unit_id(2, carry), unit_id(3, bruiser)]
    cost = 4 if kind == 1 else 5
    return [unit_id(cost, carry), unit_id(cost, bruiser), unit_id(cost, Role.PURE_TANK), unit_id(cost, Role.CC_TANK)]


N_LINES = 6
LINE_TARGETS: dict[int, list[int]] = {line: _line_targets(line // 2, line % 2) for line in range(N_LINES)}
TARGET_COPIES: dict[int, int] = {line: 9 if line // 2 == 0 else 3 for line in range(N_LINES)}  # key = line
_LINE_TARGET_SETS = {line: frozenset(t) for line, t in LINE_TARGETS.items()}
ROLL_FLOORS = [None, 50, 20, 0]  # None = 리롤 안 함(무료 리롤도 안 씀), 50 = 50 초과분만


def line_progress(p: PlayerState, line: int) -> float:
    tc = TARGET_COPIES[line]
    return sum(min(int(p.copies[u]), tc) for u in LINE_TARGETS[line]) / (tc * len(LINE_TARGETS[line]))


def aug_sum(p: PlayerState, name: str) -> float:
    return sum(getattr(a, name) for a, _ in p.augments)


# ---------------------------------------------------------------- 수입
def interest(p: PlayerState) -> int:
    cap = config.INTEREST_CAP + int(aug_sum(p, "interest_cap_bonus"))
    return min(p.gold // config.INTEREST_PER, cap)


def streak_bonus(streak: int) -> int:
    s = abs(streak)
    return 0 if s < 2 else 1 if s <= 4 else 2 if s == 5 else 3


def _aug_round_gold(p: PlayerState) -> float:
    g = aug_sum(p, "gold_per_round")
    if p.streak <= -2:  # "연패 중" = 연패 보너스와 같은 기준(2연패 이상)
        g += aug_sum(p, "lose_streak_gold")
    return g


def add_gold(p: PlayerState, amount: float) -> None:
    """소수 골드는 `fractional_gold`에 누적했다가 정수가 되면 지급."""
    total = p.fractional_gold + amount
    whole = int(total + 1e-9)
    p.gold += whole
    p.fractional_gold = max(0.0, total - whole)


def income(p: PlayerState, stage: int | None = None, round_idx: int | None = None) -> int:
    """이번 라운드 수입: 기본(스테이지 1·2-1은 EARLY_INCOME) + 이자 + 연속 보너스 + 증강 (정수 지급분)."""
    base = config.EARLY_INCOME.get((stage, round_idx), config.BASE_INCOME)
    return base + interest(p) + streak_bonus(p.streak) + int(p.fractional_gold + _aug_round_gold(p) + 1e-9)


def grant_income(p: PlayerState, stage: int, round_idx: int) -> None:
    base = config.EARLY_INCOME.get((stage, round_idx), config.BASE_INCOME)
    p.gold += base + interest(p) + streak_bonus(p.streak)
    add_gold(p, _aug_round_gold(p))


# ---------------------------------------------------------------- XP·레벨
def add_xp(p: PlayerState, n: int) -> None:
    if p.level >= config.MAX_LEVEL:
        return
    p.xp += n
    while p.level < config.MAX_LEVEL and p.xp >= config.LEVEL_XP[p.level]:
        p.xp -= config.LEVEL_XP[p.level]
        p.level += 1
    if p.level >= config.MAX_LEVEL:
        p.xp = 0


def buy_xp_to_next_level(p: PlayerState) -> None:
    """XP_COST골드씩 XP 구매: 다음 레벨 도달 또는 골드 부족까지. 레벨 9에선 no-op."""
    start = p.level
    while p.level == start and p.level < config.MAX_LEVEL and p.gold >= config.XP_COST:
        p.gold -= config.XP_COST
        add_xp(p, config.XP_COST)


# ---------------------------------------------------------------- 상점
def sell_value(cost: int, copies: int) -> int:
    penalty = (copies // 9 + (copies % 9) // 3) if cost >= 2 else 0
    return cost * copies - penalty


def sell_unit(p: PlayerState, pool: UnitPool, uid: int) -> None:
    n = int(p.copies[uid])
    if n:
        p.gold += sell_value(UNITS[uid].cost, n)
        pool.give_back(uid, n)
        p.copies[uid] = 0


def return_all_units(p: PlayerState, pool: UnitPool) -> None:
    """탈락 시 보유 기물을 전부 풀로 반환 (골드 환급 없음)."""
    for uid in np.flatnonzero(p.copies):
        pool.give_back(int(uid), int(p.copies[uid]))
    p.copies[:] = 0


def _power_of(p: PlayerState, uid: int) -> float:
    u = UNITS[uid]
    return unit_base_power(u, star_of(int(p.copies[uid]), u.cost))


def trim_bench(p: PlayerState, pool: UnitPool) -> None:
    """보유 고유 기물 수가 레벨(보드 칸)을 넘으면 가장 약한 비타깃 기물부터 판매."""
    targets = _LINE_TARGET_SETS[p.line]
    owned = [int(u) for u in np.flatnonzero(p.copies)]
    excess = len(owned) - p.level
    if excess <= 0:
        return
    cands = sorted((u for u in owned if u not in targets), key=lambda u: (_power_of(p, u), UNITS[u].cost, u))
    for uid in cands[:excess]:
        sell_unit(p, pool, uid)


def _buy(p: PlayerState, pool: UnitPool, uid: int) -> None:
    pool.take(uid)
    p.gold -= UNITS[uid].cost
    p.copies[uid] += 1


def shop_and_buy(p: PlayerState, pool: UnitPool, shop: list[int], stage: int | None = None) -> None:
    """모든 플레이어 공통 자동 구매: (1) 목표 사본 미만인 라인 타깃 (2) 보드가 덜 찼으면 가장 비싼 새 기물 (3) 패스.
    리롤 도우미 증강: 리롤 라인 타깃을 살 때 확률적으로 사본 1개 추가(무료).
    v2 F5: 스테이지 ≤ PAIR_BUY_MAX_STAGE면 (2) 뒤에 보유 기물 중 2성 미만(사본 1–2장)인 기물의 사본을 산다."""
    shop = list(shop)
    targets = _LINE_TARGET_SETS[p.line]
    tc = TARGET_COPIES[p.line]
    extra_prob = min(1.0, aug_sum(p, "reroll_extra_copy_prob")) if p.line // 2 == 0 else 0.0
    for i, uid in enumerate(shop):
        if uid in targets and p.copies[uid] < tc and p.gold >= UNITS[uid].cost and pool.remaining[uid] > 0:
            _buy(p, pool, uid)
            shop[i] = -1
            if extra_prob > 0 and p.copies[uid] < tc and pool.remaining[uid] > 0 and pool.rng.random() < extra_prob:
                pool.take(uid)
                p.copies[uid] += 1
    while np.count_nonzero(p.copies) < p.level:
        best = -1
        for i, uid in enumerate(shop):
            if (uid >= 0 and p.copies[uid] == 0 and UNITS[uid].cost <= p.gold and pool.remaining[uid] > 0
                    and (best < 0 or UNITS[uid].cost > UNITS[shop[best]].cost)):
                best = i
        if best < 0:
            break
        _buy(p, pool, shop[best])
        shop[best] = -1
    if config.ENV_VERSION >= 2 and stage is not None and stage <= config.PAIR_BUY_MAX_STAGE:
        for i, uid in enumerate(shop):
            if (uid >= 0 and 1 <= p.copies[uid] < 3 and p.gold >= UNITS[uid].cost and pool.remaining[uid] > 0):
                _buy(p, pool, uid)
                shop[i] = -1
    trim_bench(p, pool)


def roll_until(p: PlayerState, pool: UnitPool, floor: int | None, max_rolls: int = 60,
               stage: int | None = None) -> int:
    """무료 리롤을 먼저 소진한 뒤, 골드 − ROLL_COST ≥ floor인 동안 리롤+자동구매. 라인 완성 시 중단. 리롤 횟수 반환."""
    if floor is None:
        return 0
    rolls = 0
    while p.free_rerolls > 0 and rolls < max_rolls and line_progress(p, p.line) < 1.0:
        p.free_rerolls -= 1
        rolls += 1
        shop_and_buy(p, pool, pool.roll_shop(p.level), stage)
    while p.gold - config.ROLL_COST >= floor and rolls < max_rolls and line_progress(p, p.line) < 1.0:
        p.gold -= config.ROLL_COST
        rolls += 1
        shop_and_buy(p, pool, pool.roll_shop(p.level), stage)
    return rolls


# ---------------------------------------------------------------- 증강
def apply_augment(p: PlayerState, aug: Augment, tier: int, rng: np.random.Generator) -> None:
    s = scaled(aug, tier)
    p.augments.append((s, tier))
    p.gold += s.gold_now
    add_xp(p, s.xp_now)
    for _ in range(s.components_now):
        p.components.append(sample_component(rng))
    for _ in range(s.carry_item_now):
        if len(p.items) < config.MAX_ITEMS:
            p.items.append(Item.AD_CARRY_ITEM if rng.random() < 0.5 else Item.AP_CARRY_ITEM)
    p.free_rerolls += s.free_rerolls
