import numpy as np

from tftrl.augments import AUGMENT_BY_NAME
from tftrl.config import POOL_SIZE, ROLL_COST
from tftrl.items import Component
from tftrl.player import (
    LINE_TARGETS, PlayerState, add_xp, apply_augment, buy_xp_to_next_level, grant_income, interest,
    line_progress, roll_until, sell_value, shop_and_buy, streak_bonus,
)
from tftrl.pool import UnitPool, sample_component
from tftrl.units import UNITS


def test_interest_and_cap():
    p = PlayerState(pid=0); p.gold = 57
    assert interest(p) == 5; p.gold = 37; assert interest(p) == 3


def test_interest_cap_augment():
    rng = np.random.default_rng(0)
    p = PlayerState(pid=0); apply_augment(p, AUGMENT_BY_NAME["이자 확장"], 1, rng)  # +2 × 1.2 → +2
    p.gold = 90
    assert interest(p) == 7


def test_streak_bonus():
    assert [streak_bonus(s) for s in (1, 2, -3, 4, -5, 6, -7)] == [0, 1, 1, 1, 2, 3, 3]


def test_grant_income_early_and_base():
    p = PlayerState(pid=0)
    grant_income(p, 1, 2); assert p.gold == 2
    p.gold = 20; p.streak = -3
    grant_income(p, 3, 1); assert p.gold == 20 + 5 + 2 + 1


def test_fractional_gold_accumulates():
    rng = np.random.default_rng(0)
    p = PlayerState(pid=0); apply_augment(p, AUGMENT_BY_NAME["금고"], 0, rng)  # 실버: 0.7골드/라운드
    got = 0
    for _ in range(10):
        p.gold = 0; grant_income(p, 3, 1); got += p.gold
    assert got == 10 * 5 + 7


def test_shop_dilution():
    rng = np.random.default_rng(3); pool = UnitPool(rng)
    uid = next(u.id for u in UNITS if u.cost == 2)
    hits = sum(s == uid for _ in range(20000) for s in pool.roll_shop(6))
    assert abs(hits / 100000 - 0.40 / 13) < 0.004


def test_shop_slots_valid():
    rng = np.random.default_rng(5); pool = UnitPool(rng)
    for level in range(2, 10):
        shop = pool.roll_shop(level)
        assert len(shop) == 5 and all(s == -1 or 0 <= s < 30 for s in shop)
    assert all(UNITS[s].cost == 1 for _ in range(200) for s in pool.roll_shop(2) if s >= 0)


def test_sample_component_weights():
    rng = np.random.default_rng(6)
    draws = [sample_component(rng) for _ in range(16000)]
    assert abs(draws.count(Component.AP) / 16000 - 2 / 8) < 0.02
    assert abs(draws.count(Component.AD) / 16000 - 3 / 8) < 0.02


def test_free_rerolls_used_first():
    rng = np.random.default_rng(4); pool = UnitPool(rng); p = PlayerState(pid=0); p.gold, p.free_rerolls = 10, 5
    rolls = roll_until(p, pool, floor=50); assert rolls == 5 and p.free_rerolls == 0


def test_no_roll_mode_keeps_free_rerolls():
    rng = np.random.default_rng(4); pool = UnitPool(rng); p = PlayerState(pid=0); p.gold, p.free_rerolls = 60, 5
    assert roll_until(p, pool, floor=None) == 0 and p.free_rerolls == 5 and p.gold == 60


def test_sell_value():
    assert sell_value(1, 3) == 3 and sell_value(2, 3) == 5 and sell_value(3, 9) == 26


def test_buy_xp_levels_up():
    # plan의 원래 테스트는 xp=0이었지만 LEVEL_XP[4]=10이라 4골드×2로는 레벨업이 안 된다 → xp=2에서 시작.
    p = PlayerState(pid=0); p.level, p.xp, p.gold = 4, 2, 12
    buy_xp_to_next_level(p); assert p.level == 5 and p.gold == 4 and p.xp == 0


def test_buy_xp_noop_at_level9():
    p = PlayerState(pid=0); p.level, p.gold = 9, 50
    buy_xp_to_next_level(p); assert p.level == 9 and p.gold == 50


def test_add_xp_multi_level():
    p = PlayerState(pid=0)
    add_xp(p, 2 + 6 + 1); assert p.level == 4 and p.xp == 1


def test_actions_never_make_gold_negative():
    rng = np.random.default_rng(0); pool = UnitPool(rng); p = PlayerState(pid=0); p.gold = 3
    buy_xp_to_next_level(p); roll_until(p, pool, floor=0); assert p.gold >= 0


def test_gold_never_negative_random():
    rng = np.random.default_rng(10); pool = UnitPool(rng)
    for i in range(200):
        p = PlayerState(pid=0); p.gold = int(rng.integers(0, 30)); p.level = int(rng.integers(2, 10))
        p.line = int(rng.integers(0, 6))
        buy_xp_to_next_level(p); roll_until(p, pool, floor=[None, 50, 20, 0][i % 4])
        assert p.gold >= 0
        for uid in np.flatnonzero(p.copies):
            pool.give_back(int(uid), int(p.copies[uid]))


def test_roll_respects_floor():
    rng = np.random.default_rng(1); pool = UnitPool(rng); p = PlayerState(pid=0); p.gold, p.level = 70, 6
    rolls = roll_until(p, pool, floor=50); assert rolls * ROLL_COST <= 70 - 50


def test_pool_conservation():
    rng = np.random.default_rng(2); pool = UnitPool(rng); ps = [PlayerState(pid=i) for i in range(8)]
    for p in ps:
        p.gold, p.level = 100, 7; roll_until(p, pool, floor=0)
    for c in range(1, 6):
        ids = [u.id for u in UNITS if u.cost == c]
        assert all(pool.remaining[i] + sum(p.copies[i] for p in ps) == POOL_SIZE[c] for i in ids)


def test_board_limit_after_shopping():
    rng = np.random.default_rng(7); pool = UnitPool(rng); p = PlayerState(pid=0); p.gold, p.level, p.line = 100, 5, 0
    roll_until(p, pool, floor=0)
    owned = set(np.flatnonzero(p.copies).tolist())
    assert len(owned) <= max(p.level, len(owned & set(LINE_TARGETS[0])))


def test_shop_buys_targets():
    rng = np.random.default_rng(8); pool = UnitPool(rng); p = PlayerState(pid=0); p.gold, p.level, p.line = 20, 6, 3
    carry = LINE_TARGETS[3][0]
    shop_and_buy(p, pool, [carry, -1, -1, -1, -1])
    assert p.copies[carry] == 1 and p.gold == 20 - UNITS[carry].cost


def test_line_progress_reroll_full():
    p = PlayerState(pid=0); p.line = 0
    for uid in LINE_TARGETS[0]: p.copies[uid] = 9
    assert line_progress(p, 0) == 1.0


def test_apply_augment_effects():
    rng = np.random.default_rng(9)
    p = PlayerState(pid=0)
    apply_augment(p, AUGMENT_BY_NAME["목돈"], 2, rng); assert p.gold == 34
    apply_augment(p, AUGMENT_BY_NAME["재료 꾸러미"], 1, rng); assert len(p.components) == 2
    apply_augment(p, AUGMENT_BY_NAME["리롤 뭉치"], 0, rng); assert p.free_rerolls == 7
    assert [a.name for a, _ in p.augments] == ["목돈", "재료 꾸러미", "리롤 뭉치"]
    q = PlayerState(pid=1); apply_augment(q, AUGMENT_BY_NAME["완성품"], 1, rng)
    assert len(q.items) == 1 and q.items[0].name in ("AD_CARRY_ITEM", "AP_CARRY_ITEM")
