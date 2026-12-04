import numpy as np
import pytest

from tftrl import config
from tftrl.augments import AUGMENT_BY_NAME
from tftrl.board import assign_items, board_power, board_units, cc_reduction, filler_power, frontline_coef
from tftrl.items import Item
from tftrl.player import LINE_TARGETS, PlayerState, apply_augment
from tftrl.units import UNITS, Role, unit_base_power, unit_id


def make_player(line: int, carry_copies: int, level: int = 6) -> PlayerState:
    p = PlayerState(pid=0)
    p.line, p.level = line, level
    p.copies[LINE_TARGETS[line][0]] = carry_copies
    for uid in LINE_TARGETS[line][1:]:
        p.copies[uid] = 3
    return p


def with_items(p: PlayerState, items: list[Item]) -> PlayerState:
    p.items = list(items)
    return p


def completed_reroll(carry_copies: int = 9, level: int = 7, items=None) -> PlayerState:
    """AD 리롤 라인(2코 AD 딜러 + 3코 AD 브루저) + 덱 밖 전열 2성 2명(2코 순수 탱커·CC 탱커)."""
    p = PlayerState(pid=0)
    p.line, p.level = 0, level
    for uid in LINE_TARGETS[0]:
        p.copies[uid] = carry_copies
    p.copies[unit_id(2, Role.PURE_TANK)] = 3
    p.copies[unit_id(2, Role.CC_TANK)] = 3
    p.items = [Item.AD_CARRY_ITEM] * 3 if items is None else list(items)
    return p


def completed_deck(line: int, level: int) -> PlayerState:
    """4코(line 2) / 고밸류(line 4) AD 라인: 덱 4종 전부 2성 + 캐리에 딱 맞는 아이템 3개."""
    p = PlayerState(pid=0)
    p.line, p.level = line, level
    for uid in LINE_TARGETS[line]:
        p.copies[uid] = 3
    p.items = [Item.AD_CARRY_ITEM] * 3
    return p


# ------------------------------------------------------------------ 보드 구성·아이템 배정
def test_board_units_limited_by_level_targets_first():
    p = make_player(line=0, carry_copies=3, level=3)
    p.copies[unit_id(5, Role.PURE_TANK)] = 1
    p.copies[unit_id(1, Role.CC_TANK)] = 1
    ids = [u.id for u, _ in board_units(p)]
    assert len(ids) == 3 and set(ids[:2]) == set(LINE_TARGETS[0])
    assert ids[2] == unit_id(5, Role.PURE_TANK)


def test_assign_items_max_three_and_fit():
    p = make_player(line=1, carry_copies=9)
    units = board_units(p)
    alloc = assign_items(units, [Item.AP_CARRY_ITEM] * 4, frozenset(LINE_TARGETS[1][:2]))
    assert all(len(a) <= 3 for a in alloc) and sum(len(a) for a in alloc) == 4
    carry_idx = next(i for i, (u, _) in enumerate(units) if u.id == LINE_TARGETS[1][0])
    assert len(alloc[carry_idx]) == 3


def test_items_go_to_fitting_deck_carry_first():
    """딱 맞는 캐리 우선: 덱 밖의 더 비싼 AD 딜러가 있어도 AD 딜템은 덱 캐리에, 탱템은 (캐리에 안 맞으므로) 전열에."""
    p = PlayerState(pid=0); p.line, p.level = 0, 4
    p.copies[LINE_TARGETS[0][0]] = 1                 # 2코 AD 딜러 (덱 캐리)
    p.copies[unit_id(5, Role.AD_CARRY)] = 1          # 덱 밖 5코 AD 딜러
    p.copies[unit_id(1, Role.PURE_TANK)] = 1         # 덱 밖 전열
    units = board_units(p)
    alloc = assign_items(units, [Item.TANK_ITEM, Item.AD_CARRY_ITEM, Item.AD_CARRY_ITEM],
                         frozenset(LINE_TARGETS[0][:2]))
    got = {u.id: a for (u, _), a in zip(units, alloc)}
    assert got[LINE_TARGETS[0][0]] == [Item.AD_CARRY_ITEM] * 2
    assert got[unit_id(1, Role.PURE_TANK)] == [Item.TANK_ITEM]
    assert got[unit_id(5, Role.AD_CARRY)] == []


def test_empty_board_zero_power():
    assert board_power(PlayerState(pid=0)) == 0.0


# ------------------------------------------------------------------ v3 공식 (spec §10.0b)
def test_level_does_not_add_power():
    p = completed_reroll(level=7)
    a = board_power(p)
    p.level = 9
    assert board_power(p) == pytest.approx(a)


def test_completed_reroll_strong_at_level7():
    reroll_l7 = board_power(completed_reroll(level=7))
    fourcost_l8 = board_power(completed_deck(line=2, level=8))
    assert reroll_l7 >= 0.9 * fourcost_l8


def test_highvalue_ceiling():
    assert board_power(completed_deck(line=4, level=9)) > board_power(completed_reroll(level=7))


def test_item_mismatch_penalty():
    fit = [Item.AD_CARRY_ITEM] * 3 + [Item.AD_BRUISER_ITEM] * 3
    none = [Item.AP_CARRY_ITEM] * 3 + [Item.AP_BRUISER_ITEM] * 3  # AD 캐리 2명에게 전부 "안 맞음"
    assert board_power(completed_reroll(items=none)) <= 0.6 * board_power(completed_reroll(items=fit))


def test_unfinished_line_weak():
    for copies in (1, 2):
        assert board_power(completed_reroll(carry_copies=copies)) <= 0.35 * board_power(completed_reroll())


def test_filler_capped():
    """덱 밖 기물(전열이 아닌 비싼 딜러 2성 5명, 기본 파워 합이 상한보다 훨씬 큼)을 더해도 보조 기물 항 ≤ FILLER_CAP."""
    p = completed_reroll(level=9)
    base = board_power(p)
    extra = [unit_id(c, r) for c in (4, 5) for r in (Role.AD_CARRY, Role.AP_CARRY)] + [unit_id(3, Role.AP_CARRY)]
    for uid in extra:
        p.copies[uid] = 3
    assert sum(unit_base_power(UNITS[uid], 2) for uid in extra) * config.FILLER_WEIGHT > config.FILLER_CAP
    units = board_units(p)
    assert len(units) == 9
    assert 0 < filler_power(units, frozenset(LINE_TARGETS[0])) <= config.FILLER_CAP
    assert 0 < board_power(p) - base <= config.FILLER_CAP + 1e-9


def test_frontline_coef_range():
    nothing = [(UNITS[unit_id(2, Role.AD_CARRY)], 3)]
    assert frontline_coef(nothing, [[]]) == pytest.approx(config.FRONTLINE_MIN)
    wall = [(UNITS[unit_id(c, Role.PURE_TANK)], 2) for c in (1, 2, 3, 4)]
    assert frontline_coef(wall, [[]] * 4) == pytest.approx(config.FRONTLINE_MAX)
    one = [(UNITS[unit_id(1, Role.PURE_TANK)], 1)]
    assert frontline_coef(one, [[]]) < frontline_coef(one, [[Item.TANK_ITEM]])


def test_matching_item_beats_mismatched():
    p = make_player(line=1, carry_copies=9)            # AP 리롤, 캐리 3성
    p.items = [Item.AP_CARRY_ITEM]; a = board_power(p)
    p.items = [Item.AD_CARRY_ITEM]; b = board_power(p)
    assert a > b


def test_reroll_items_amplified_by_three_star():
    lo, hi = make_player(line=1, carry_copies=3), make_player(line=1, carry_copies=9)
    def gain(p):
        base = board_power(p)
        return board_power(with_items(p, [Item.AP_CARRY_ITEM] * 2)) - base
    assert gain(hi) > gain(lo)


def test_frontline_raises_power():
    """같은 덱 캐리에 덱 밖 전열을 붙이면 (보조 기물 항 + 전열 계수로) 파워가 오른다."""
    p = PlayerState(pid=0); p.line, p.level = 0, 4
    p.copies[LINE_TARGETS[0][0]] = 3
    a = board_power(p)
    p.copies[unit_id(1, Role.PURE_TANK)] = 1
    p.copies[unit_id(1, Role.CC_TANK)] = 1
    assert board_power(p) > a


def test_loss_mode_halves():
    p = make_player(line=2, carry_copies=3); full = board_power(p); p.loss_mode = True
    assert board_power(p) == pytest.approx(full * 0.5)


def test_power_noise_and_augments():
    rng = np.random.default_rng(0)
    p = make_player(line=2, carry_copies=3); base = board_power(p)  # 덱 기물만 → 보조 기물 항 0
    p.power_noise = 1.1; assert board_power(p) == pytest.approx(base * 1.1)
    p.power_noise = 1.0
    apply_augment(p, AUGMENT_BY_NAME["강화"], 1, rng)
    assert board_power(p) == pytest.approx(base * (1 + 0.12 * 1.2))


def test_level9_augment_only_at_level9():
    rng = np.random.default_rng(0)
    p = make_player(line=4, carry_copies=3, level=8); apply_augment(p, AUGMENT_BY_NAME["큰 그림"], 1, rng)
    q = make_player(line=4, carry_copies=3, level=8)
    p.level = 8; assert board_power(p) == pytest.approx(board_power(q))
    p.level = q.level = 9; assert board_power(p) == pytest.approx(board_power(q) * (1 + 0.10 * 1.2))


def test_cc_reduction():
    p = PlayerState(pid=0); p.level = 3
    assert cc_reduction(p) == 0.0
    p.copies[unit_id(4, Role.CC_TANK)] = 3  # 2성 → 0.08
    assert cc_reduction(p) == pytest.approx(0.08)
    apply_augment(p, AUGMENT_BY_NAME["약화"], 1, np.random.default_rng(0))
    assert cc_reduction(p) == pytest.approx(0.08 + 0.12)
