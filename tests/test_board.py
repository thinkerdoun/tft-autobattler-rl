import numpy as np
import pytest

from tftrl.augments import AUGMENT_BY_NAME
from tftrl.board import assign_items, board_power, board_units, cc_reduction
from tftrl.items import Item
from tftrl.player import LINE_TARGETS, PlayerState, apply_augment
from tftrl.units import UNITS, Role, unit_id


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


def make_player_only_carries() -> PlayerState:
    p = PlayerState(pid=0); p.level = 4
    for c in (1, 2, 3):
        p.copies[unit_id(c, Role.AD_CARRY)] = 1
    p.copies[unit_id(4, Role.AD_CARRY)] = 1
    return p


def make_player_carries_plus_tanks() -> PlayerState:
    p = PlayerState(pid=0); p.level = 4
    p.copies[unit_id(4, Role.AD_CARRY)] = 1
    p.copies[unit_id(3, Role.AD_CARRY)] = 1
    p.copies[unit_id(1, Role.PURE_TANK)] = 1
    p.copies[unit_id(1, Role.CC_TANK)] = 1
    return p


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
    alloc = assign_items(units, [Item.AP_CARRY_ITEM] * 4)
    assert all(len(a) <= 3 for a in alloc) and sum(len(a) for a in alloc) == 4
    carry_idx = next(i for i, (u, _) in enumerate(units) if u.id == LINE_TARGETS[1][0])
    assert len(alloc[carry_idx]) == 3


def test_empty_board_zero_power():
    assert board_power(PlayerState(pid=0)) == 0.0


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


def test_frontline_penalty():
    assert board_power(make_player_only_carries()) < board_power(make_player_carries_plus_tanks())


def test_loss_mode_halves():
    p = make_player(line=2, carry_copies=3); full = board_power(p); p.loss_mode = True
    assert board_power(p) == pytest.approx(full * 0.5)


def test_power_noise_and_augments():
    rng = np.random.default_rng(0)
    p = make_player(line=2, carry_copies=3); base = board_power(p)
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
