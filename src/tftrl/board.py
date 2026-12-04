"""보드 구성·아이템 장착·보드 파워 v3 (spec §10.0b — §5.5의 기물 수 합산 공식을 대체).

보드 파워 = 캐리 파워 × 전열 계수 × 시너지 계수 × 증강 배율 + 보조 기물 항
- 캐리 파워: 덱(라인)의 캐리 2명(`LINE_TARGETS[line][:2]` — 딜러 + 같은 유형 브루저)이 보드에 있으면
  Σ 기물 기본 파워(코스트 × 별) × 아이템 배율(장착 아이템별 ITEM_MULT 곱) × (1 + 상징 라인 배율).
- 전열 계수: FRONTLINE_MIN..MAX. 보드의 탱커·브루저 별(역할 가중) + 캐리가 아닌 전열이 든 탱템·브루저템.
- 시너지 계수: 1 + SYNERGY_MAX × (보드에 있는 덱 핵심 기물 종류 / 덱 종류 수) + 상징 증강 보너스.
- 증강 배율: (1 + 강화류 power_mult) × (레벨 9면 1 + 큰 그림 level9_power_mult).
- 보조 기물 항: 덱 밖 기물 기본 파워 합 × FILLER_WEIGHT, 상한 FILLER_CAP.
레벨은 보드 칸 수(어떤 기물이 올라가는지)와 상점 확률에만 영향을 주고, 파워 공식에는 들어가지 않는다.
"""
import numpy as np

from tftrl import config
from tftrl.items import Item, fit
from tftrl.player import LINE_TARGETS, PlayerState, aug_sum
from tftrl.units import UNITS, Role, Unit, star_of, unit_base_power

FRONT_ROLES = frozenset({Role.PURE_TANK, Role.CC_TANK, Role.AD_BRUISER, Role.AP_BRUISER})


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


def assign_items(units: list[tuple[Unit, int]], items: list[Item], carry_ids: frozenset[int]) -> list[list[Item]]:
    """아이템 배정 규칙 (기물당 최대 MAX_ITEMS_PER_UNIT개, 보유 순서대로 아래 단계를 차례로 적용):
    1. 덱 캐리(`carry_ids`) 중 그 아이템이 "딱 맞음"인 캐리 (둘 다면 기본 파워가 높은 쪽)
    2. 캐리가 아닌 전열 기물(탱커·브루저) 중 "딱 맞음" → 3. 같은 전열 중 "부분 궁합" (전열 점수 높은 기물부터)
    4. 덱 캐리 중 "부분 궁합" → 5. 덱 캐리 아무나("안 맞음", 기본 파워 높은 쪽부터)
    남은 아이템은 장착되지 않는다. 덱 밖 딜러에게는 가지 않는다."""
    alloc: list[list[Item]] = [[] for _ in units]
    base = [unit_base_power(u, s) for u, s in units]
    carries = sorted((i for i, (u, _) in enumerate(units) if u.id in carry_ids), key=lambda i: -base[i])
    front = sorted((i for i, (u, _) in enumerate(units) if u.id not in carry_ids and u.role in FRONT_ROLES),
                   key=lambda i: -config.FRONTLINE_WEIGHTS[units[i][0].role.name] * units[i][1])
    passes = [(carries, ("fit",)), (front, ("fit",)), (front, ("partial",)), (carries, ("partial",)),
              (carries, ("fit", "partial", "none"))]
    rest = list(items)
    for cands, levels in passes:
        left = []
        for item in rest:
            tgt = next((i for i in cands if len(alloc[i]) < config.MAX_ITEMS_PER_UNIT
                        and fit(item, units[i][0].role) in levels), None)
            if tgt is None:
                left.append(item)
            else:
                alloc[tgt].append(item)
        rest = left
    return alloc


def frontline_coef(units: list[tuple[Unit, int]], alloc: list[list[Item]],
                   carry_ids: frozenset[int] = frozenset()) -> float:
    """전열 계수: 탱커·브루저 별 × 역할 가중 + 캐리가 아닌 전열 기물의 아이템 점수 → [MIN, MAX]."""
    points = 0.0
    for (u, star), its in zip(units, alloc):
        if u.role not in FRONT_ROLES:
            continue
        points += config.FRONTLINE_WEIGHTS[u.role.name] * star
        if u.id not in carry_ids:
            points += sum(config.FRONTLINE_ITEM_POINTS[fit(i, u.role)] for i in its)
    return min(config.FRONTLINE_MAX, config.FRONTLINE_MIN + config.FRONTLINE_PER_POINT * points)


def filler_power(units: list[tuple[Unit, int]], deck: frozenset[int]) -> float:
    """보조 기물 항: 덱 밖 기물 기본 파워 합 × FILLER_WEIGHT, 상한 FILLER_CAP."""
    total = sum(unit_base_power(u, s) for u, s in units if u.id not in deck)
    return min(config.FILLER_CAP, config.FILLER_WEIGHT * total)


def n_emblems(p: PlayerState) -> int:
    return sum("emblem" in a.tags for a, _ in p.augments)


def board_power(p: PlayerState) -> float:
    units = board_units(p)
    if not units:
        return 0.0
    deck = frozenset(LINE_TARGETS[p.line])
    carry_ids = frozenset(LINE_TARGETS[p.line][:2])
    alloc = assign_items(units, p.items, carry_ids)
    carry = 0.0
    for (u, star), its in zip(units, alloc):
        if u.id in carry_ids:
            power = unit_base_power(u, star)
            for i in its:
                power *= config.ITEM_MULT[fit(i, u.role)]
            carry += power
    carry *= 1 + aug_sum(p, "line_power_mult")
    kinds = sum(u.id in deck for u, _ in units)
    synergy = 1 + config.SYNERGY_MAX * kinds / len(deck) + config.EMBLEM_SYNERGY * n_emblems(p)
    aug_mult = 1 + aug_sum(p, "power_mult")
    if p.level >= config.MAX_LEVEL:
        aug_mult *= 1 + aug_sum(p, "level9_power_mult")
    total = carry * frontline_coef(units, alloc, carry_ids) * synergy * aug_mult + filler_power(units, deck)
    total *= p.power_noise
    if p.loss_mode:
        total *= config.LOSS_STREAK_BOARD_MULT
    return total


def cc_reduction(p: PlayerState) -> float:
    """상대 보드 파워에 곱할 감소율: CC 탱커 별 합 × 0.04 (상한 0.25) + 약화 증강."""
    cc_stars = sum(s for u, s in board_units(p) if u.role is Role.CC_TANK)
    return min(config.CC_CAP, config.CC_PER_STAR * cc_stars) + aug_sum(p, "enemy_mult")
