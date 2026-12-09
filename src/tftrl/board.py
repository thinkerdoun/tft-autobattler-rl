"""보드 구성·아이템 장착·보드 파워 v3 (spec §10.0b — §5.5의 기물 수 합산 공식을 대체).

보드 파워 = 캐리 파워 × 전열 계수 × 시너지 계수 × 증강 배율 + 보조 기물 항
- 캐리 파워: 덱(라인)의 캐리 2명(`LINE_TARGETS[line][:2]` — 딜러 + 같은 유형 브루저)이 보드에 있으면
  Σ 기물 기본 파워(코스트 × 별) × 아이템 배율(장착 아이템별 ITEM_MULT 곱) × (1 + 상징 라인 배율).
- 전열 계수: FRONTLINE_MIN..MAX. 보드의 탱커·브루저 별(역할 가중) + 캐리가 아닌 전열이 든 탱템·브루저템.
- 시너지 계수: 1 + SYNERGY_MAX × (보드에 있는 덱 핵심 기물 종류 / 덱 종류 수) + 상징 증강 보너스.
- 증강 배율: (1 + 강화류 power_mult) × (레벨 9면 1 + 큰 그림 level9_power_mult).
- 보조 기물 항: 덱 밖 기물 기본 파워 합 × FILLER_WEIGHT, 상한 FILLER_CAP.
레벨은 보드 칸 수(어떤 기물이 올라가는지)와 상점 확률에만 영향을 주고, 파워 공식에는 들어가지 않는다.

v2(`config.ENV_VERSION >= 2`):
- F4: 보드 파워는 라벨(`p.line`)이 아니라 보유 기물로 계산한다. 6개 라인 각각을 "덱"으로 놓고 위 공식을 계산해
  가장 강한 라인(= 실제로 보드에 올린 기물 구성)을 쓴다(`board_line`). 라인 행동은 구매·리롤 목표만 정한다.
- F5: 덱 캐리가 보드에 없으면 아이템은 보드의 가장 강한 기물(임시 캐리)에 배정되고, 그 기물의 보조 기물 항
  기여에 아이템 배율이 곱해진다.
"""
import numpy as np

from tftrl import config
from tftrl.items import Item, fit
from tftrl.player import LINE_TARGETS, N_LINES, PlayerState, aug_sum
from tftrl.units import UNITS, Role, Unit, star_of, unit_base_power

FRONT_ROLES = frozenset({Role.PURE_TANK, Role.CC_TANK, Role.AD_BRUISER, Role.AP_BRUISER})


def board_units(p: PlayerState, line: int | None = None) -> list[tuple[Unit, int]]:
    """보드에 올라가는 (기물, 별): 라인 타깃 우선, 그다음 파워 내림차순, 상위 `p.level`개.
    `line`을 주지 않으면 v1은 라벨(`p.line`), v2는 보유 기물 기준 최강 라인(`board_line`)."""
    if line is None:
        line = board_line(p)
    targets = set(LINE_TARGETS[line])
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


def filler_power(units: list[tuple[Unit, int]], deck: frozenset[int], alloc: list[list[Item]] | None = None,
                 temp_carry: int | None = None) -> float:
    """보조 기물 항: 덱 밖 기물 기본 파워 합 × FILLER_WEIGHT, 상한 FILLER_CAP.
    v2 F5: 임시 캐리(`temp_carry`)는 장착 아이템 배율(ITEM_MULT 곱)을 곱해 더한다."""
    total = 0.0
    for i, (u, s) in enumerate(units):
        if u.id in deck:
            continue
        power = unit_base_power(u, s)
        if temp_carry is not None and u.id == temp_carry:
            for it in alloc[i]:
                power *= config.ITEM_MULT[fit(it, u.role)]
        total += power
    return min(config.FILLER_CAP, config.FILLER_WEIGHT * total)


def n_emblems(p: PlayerState) -> int:
    return sum("emblem" in a.tags for a, _ in p.augments)


def _line_power(p: PlayerState, line: int) -> float:
    """`line`을 덱으로 놓았을 때의 보드 파워(파워 노이즈·연패 운영 배율 적용 전)."""
    units = board_units(p, line)
    if not units:
        return 0.0
    deck = frozenset(LINE_TARGETS[line])
    carry_ids = frozenset(LINE_TARGETS[line][:2])
    temp_carry = None
    if config.ENV_VERSION >= 2 and not any(u.id in carry_ids for u, _ in units):
        # F5: 덱 캐리가 없으면 가장 강한 기물이 아이템을 받는다
        temp_carry = max(units, key=lambda t: (unit_base_power(t[0], t[1]), t[0].cost, -t[0].id))[0].id
        alloc = assign_items(units, p.items, frozenset({temp_carry}))
    else:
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
    return carry * frontline_coef(units, alloc, carry_ids) * synergy * aug_mult + filler_power(units, deck, alloc,
                                                                                               temp_carry)


def _line_powers(p: PlayerState) -> list[float]:
    """v2: 6개 라인 각각의 `_line_power`. 값은 보유 기물·레벨·아이템·증강으로만 정해지므로(라벨 무관) 그 상태를 키로
    플레이어 객체에 캐시한다. 덱 기물을 하나도 갖지 않은 라인들은 보드·아이템 배정·파워가 모두 같아 한 번만 계산한다."""
    key = (p.copies.tobytes(), p.level, tuple(p.items), tuple((a.id, t) for a, t in p.augments))
    cached = getattr(p, "_line_power_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    powers, no_deck = [], None
    for line in range(N_LINES):
        if any(p.copies[u] for u in LINE_TARGETS[line]):
            powers.append(_line_power(p, line))
        else:
            if no_deck is None:
                no_deck = _line_power(p, line)
            powers.append(no_deck)
    p._line_power_cache = (key, powers)
    return powers


def board_line(p: PlayerState) -> int:
    """보드 파워 계산에 쓰는 라인. v1 = 라벨, v2(F4) = 보유 기물로 가장 강한 라인(동률이면 라벨, 그다음 작은 번호)."""
    if config.ENV_VERSION < 2:
        return p.line
    powers = _line_powers(p)
    return max(range(N_LINES), key=lambda line: (powers[line], line == p.line, -line))


def board_power(p: PlayerState) -> float:
    if config.ENV_VERSION < 2:
        total = _line_power(p, p.line)
    else:
        total = max(_line_powers(p))
    if total == 0.0:
        return 0.0
    total *= p.power_noise
    if p.loss_mode:
        total *= config.LOSS_STREAK_BOARD_MULT
    return total


def cc_reduction(p: PlayerState) -> float:
    """상대 보드 파워에 곱할 감소율: CC 탱커 별 합 × 0.04 (상한 0.25) + 약화 증강."""
    cc_stars = sum(s for u, s in board_units(p) if u.role is Role.CC_TANK)
    return min(config.CC_CAP, config.CC_PER_STAR * cc_stars) + aug_sum(p, "enemy_mult")
