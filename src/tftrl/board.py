"""보드 구성·아이템 장착·보드 파워 (spec §5.5)."""
import numpy as np

from tftrl import config
from tftrl.items import Item, fit
from tftrl.player import LINE_TARGETS, PlayerState, aug_sum
from tftrl.units import CARRY_ROLES, UNITS, Role, Unit, star_of, unit_base_power


def board_units(p: PlayerState) -> list[tuple[Unit, int]]:
    """보드에 올라가는 (기물, 별): 라인 타깃 우선, 그다음 파워 내림차순, 상위 `p.level`개."""
    targets = set(LINE_TARGETS[p.line])
    owned = []
    for uid in np.flatnonzero(p.copies):
        u = UNITS[int(uid)]
        star = star_of(int(p.copies[uid]), u.cost)
        owned.append((u.id not in targets, -unit_base_power(u, star), -u.cost, u.id, u, star))
    owned.sort(key=lambda t: t[:4])
    return [(t[4], t[5]) for t in owned[:p.level]]


def assign_items(units: list[tuple[Unit, int]], items: list[Item]) -> list[list[Item]]:
    """아이템마다 이득(기물 기본 파워 × FIT_BONUS)이 최대인 기물에 그리디 배정 (기물당 최대 3개).
    이득이 큰 아이템부터 배정한다. 자리가 없으면 남는 아이템은 장착되지 않는다."""
    alloc: list[list[Item]] = [[] for _ in units]
    if not units:
        return alloc
    base = [unit_base_power(u, s) for u, s in units]

    def gain(item: Item, i: int) -> float:
        return base[i] * config.FIT_BONUS[fit(item, units[i][0].role)]

    order = sorted(items, key=lambda it: -max(gain(it, i) for i in range(len(units))))
    for item in order:
        free = [i for i in range(len(units)) if len(alloc[i]) < config.MAX_ITEMS_PER_UNIT]
        if not free:
            break
        alloc[max(free, key=lambda i: gain(item, i))].append(item)
    return alloc


def _frontline_score(units: list[tuple[Unit, int]]) -> float:
    return sum(config.FRONTLINE_WEIGHTS.get(u.role.name, 0.0) * s for u, s in units)


def n_emblems(p: PlayerState) -> int:
    return sum("emblem" in a.tags for a, _ in p.augments)


def board_power(p: PlayerState) -> float:
    units = board_units(p)
    if not units:
        return 0.0
    alloc = assign_items(units, p.items)
    targets = set(LINE_TARGETS[p.line])
    line_mult = 1 + aug_sum(p, "line_power_mult")
    front_coef = min(1.0, config.FRONTLINE_BASE + config.FRONTLINE_PER_POINT * _frontline_score(units))
    n_target = sum(u.id in targets for u, _ in units)
    synergy = min(config.SYNERGY_CAP,
                  config.SYNERGY_PER_UNIT * (n_target + config.EMBLEM_SYNERGY_UNITS * n_emblems(p)))
    total = 0.0
    for (u, star), its in zip(units, alloc):
        power = unit_base_power(u, star) * (1 + sum(config.FIT_BONUS[fit(i, u.role)] for i in its))
        if u.id in targets:
            power *= line_mult
        if u.role in CARRY_ROLES:
            power *= front_coef
        total += power
    total *= (1 + synergy) * (1 + aug_sum(p, "power_mult"))
    if p.level >= config.MAX_LEVEL:
        total *= 1 + aug_sum(p, "level9_power_mult")
    total *= p.power_noise
    if p.loss_mode:
        total *= config.LOSS_STREAK_BOARD_MULT
    return total


def cc_reduction(p: PlayerState) -> float:
    """상대 보드 파워에 곱할 감소율: CC 탱커 별 합 × 0.04 (상한 0.25) + 약화 증강."""
    cc_stars = sum(s for u, s in board_units(p) if u.role is Role.CC_TANK)
    return min(config.CC_CAP, config.CC_PER_STAR * cc_stars) + aug_sum(p, "enemy_mult")
