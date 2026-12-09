"""환경 v2(F1–F6, docs/superpowers/specs/2026-12-09-env-v2-design.md) 동작과 v1 재현성."""
import json

import numpy as np
import pytest

from tftrl import config
from tftrl.augments import AUGMENT_BY_NAME
from tftrl.board import board_line, board_power
from tftrl.bots import HighValueBot
from tftrl.combat import _damage_mult, loss_damage, resolve_pve
from tftrl.actions import Phase, action_mask, decode_round
from tftrl.items import Item
from tftrl.player import LINE_TARGETS, PlayerState, apply_augment, shop_and_buy
from tftrl.pool import UnitPool
from tftrl.units import Role, unit_id

import golden_v1


def _deck_player(line: int, copies: int = 3, level: int = 7) -> PlayerState:
    p = PlayerState(pid=0)
    p.line, p.level = line, level
    for uid in LINE_TARGETS[line]:
        p.copies[uid] = copies
    return p


# ------------------------------------------------------------------ v1 재현
def test_v1_mode_reproduces_v1_commit(v1):
    """ENV_VERSION=1이면 고정 시드 로비 8판 + 환경 에피소드 4개가 v1 커밋(62e209f)과 같다."""
    golden = json.loads(golden_v1.GOLDEN.read_text(encoding="utf-8"))
    assert golden_v1.compute() == golden


def test_v2_mode_differs_from_v1(v2):
    golden = json.loads(golden_v1.GOLDEN.read_text(encoding="utf-8"))
    assert golden_v1.compute()["lobby"] != golden["lobby"]


# ------------------------------------------------------------------ F1 PvE
@pytest.mark.parametrize("version,expect_win", [(1, False), (2, True)])
def test_f1_pve_uses_v2_table(monkeypatch, version, expect_win):
    monkeypatch.setattr(config, "ENV_VERSION", version)
    monkeypatch.setattr(config, "PVE_POWER", {**config.PVE_POWER, (1, 2): 1e6})
    monkeypatch.setattr(config, "PVE_POWER_V2", {**config.PVE_POWER_V2, (1, 2): 1e-6})
    p = _deck_player(0, copies=1, level=2)
    assert resolve_pve(p, (1, 2), 3.0, np.random.default_rng(0)) is expect_win


def test_f1_v2_early_pve_is_weaker_than_v1():
    assert all(config.PVE_POWER_V2[sr] <= config.PVE_POWER[sr] for sr in [(1, 2), (1, 3), (1, 4)])


# ------------------------------------------------------------------ F2 패배의 미학
def _with_loss_aug(streak: int) -> PlayerState:
    p = PlayerState(pid=0)
    apply_augment(p, AUGMENT_BY_NAME["패배의 미학"], 1, np.random.default_rng(0))
    p.streak = streak
    return p


def test_f2_damage_reduction_only_on_loss_streak(v2):
    for streak in (3, 1, 0, -1):
        assert _damage_mult(_with_loss_aug(streak)) == 1.0
    for streak in (-2, -5):
        assert _damage_mult(_with_loss_aug(streak)) == pytest.approx(1 - 0.2 * config.AUG_TIER_MULT[1])


def test_f2_v1_always_reduces(v1):
    assert _damage_mult(_with_loss_aug(3)) == pytest.approx(1 - 0.2 * config.AUG_TIER_MULT[1])


# ------------------------------------------------------------------ F3 패배 피해
def test_f3_loss_damage_survivor_base(v2, monkeypatch):
    monkeypatch.setattr(config, "LOSS_SURVIVOR_BASE_V2", 0.5)
    # 역전승(r = 0): 가산항 = 승자 레벨 × BASE
    assert loss_damage(5, 10.0, 20.0, 8) == config.STAGE_DAMAGE[5] + 4
    # 완승(r = 1): 가산항 = 승자 레벨
    assert loss_damage(5, 10.0, 0.0, 8) == config.STAGE_DAMAGE[5] + 8


def test_f3_v1_unchanged(v1, monkeypatch):
    monkeypatch.setattr(config, "LOSS_SURVIVOR_BASE_V2", 0.5)
    assert loss_damage(5, 10.0, 20.0, 8) == config.STAGE_DAMAGE[5] + 1


def test_f3_v2_damage_at_least_v1():
    for stage in range(2, 8):
        for pw, pl in [(10, 9.5), (10, 5), (10, 0), (10, 12)]:
            config_v = config.ENV_VERSION
            try:
                config.ENV_VERSION = 1
                d1 = loss_damage(stage, pw, pl, 8)
                config.ENV_VERSION = 2
                d2 = loss_damage(stage, pw, pl, 8)
            finally:
                config.ENV_VERSION = config_v
            assert d2 >= d1


# ------------------------------------------------------------------ F4 보유 기물 기준 보드 파워
def test_f4_power_follows_owned_units_not_label(v2):
    p = _deck_player(0, copies=9)  # 완성 AD 리롤 덱(3성)
    p.items = [Item.AD_CARRY_ITEM] * 3
    full = board_power(p)
    for label in range(6):
        p.line = label
        assert board_power(p) == pytest.approx(full)
        assert board_line(p) == 0


def test_f4_v1_label_switch_collapses_power(v1):
    p = _deck_player(0, copies=9)
    p.items = [Item.AD_CARRY_ITEM] * 3
    full = board_power(p)
    p.line = 2
    assert board_power(p) < 0.5 * full


def test_f4_picks_strongest_owned_line(v2):
    p = _deck_player(0, copies=3, level=9)  # 리롤 AD 2성
    for uid in LINE_TARGETS[4]:  # 고밸류 AD 2성 4종
        p.copies[uid] = 3
    p.line = 0
    assert board_line(p) == 4


# ------------------------------------------------------------------ F5 초반 2성 구매·아이템 임시 캐리
def _pair_shop_player(stage_gold: int = 20) -> tuple[PlayerState, UnitPool, int]:
    p = PlayerState(pid=0)
    p.line, p.level, p.gold = 2, 2, stage_gold  # 4코 AD 라인(1코 기물은 덱 밖)
    u1, u2 = unit_id(1, Role.PURE_TANK), unit_id(1, Role.AD_CARRY)
    p.copies[u1] = 1
    p.copies[u2] = 1  # 보드 가득 참(레벨 2)
    pool = UnitPool(np.random.default_rng(0))
    pool.take(u1)
    pool.take(u2)
    return p, pool, u1


def test_f5_pair_buy_in_early_stages(v2):
    p, pool, u1 = _pair_shop_player()
    shop_and_buy(p, pool, [u1, u1, -1, -1, -1], stage=2)
    assert p.copies[u1] == 3 and p.gold == 18


def test_f5_no_pair_buy_after_stage3_or_in_v1(monkeypatch):
    monkeypatch.setattr(config, "ENV_VERSION", 2)
    p, pool, u1 = _pair_shop_player()
    shop_and_buy(p, pool, [u1, u1, -1, -1, -1], stage=4)
    assert p.copies[u1] == 1
    monkeypatch.setattr(config, "ENV_VERSION", 1)
    p, pool, u1 = _pair_shop_player()
    shop_and_buy(p, pool, [u1, u1, -1, -1, -1], stage=2)
    assert p.copies[u1] == 1


def _no_carry_board() -> PlayerState:
    p = PlayerState(pid=0)
    p.line, p.level = 2, 4
    for uid in (unit_id(1, Role.AD_CARRY), unit_id(2, Role.PURE_TANK), unit_id(1, Role.CC_TANK), unit_id(3, Role.AP_CARRY)):
        p.copies[uid] = 1
    return p


def test_f5_items_contribute_without_deck_carry(v2):
    p = _no_carry_board()
    bare = board_power(p)
    p.items = [Item.AD_CARRY_ITEM, Item.HYBRID_ITEM]
    assert board_power(p) > bare


def test_f5_v1_items_do_not_contribute_without_deck_carry(v1):
    p = _no_carry_board()
    bare = board_power(p)
    p.items = [Item.AD_CARRY_ITEM, Item.HYBRID_ITEM]
    assert board_power(p) == pytest.approx(bare)


# ------------------------------------------------------------------ F6 고밸류봇
def _hv_round(stage: int, rnd: int):
    p = PlayerState(pid=0)
    a = HighValueBot().act(Phase.ROUND, p, {"stage": stage, "round": rnd}, action_mask(Phase.ROUND, p, {}),
                           np.random.default_rng(0))
    return decode_round(a)


def test_f6_highvalue_no_forced_loss_streak(v2):
    assert not any(_hv_round(2, r).loss_mode for r in (1, 2, 3, 5, 6, 7))


def test_f6_v1_highvalue_loss_streak(v1):
    assert _hv_round(2, 2).loss_mode


def test_line_power_cache_matches_uncached(v2, monkeypatch):
    """F4 캐시(_line_powers)는 결과를 바꾸지 않는다: 캐시 없이 6개 라인을 매번 계산해도 같은 판 결과."""
    from tftrl import board
    cached = golden_v1.compute()

    def uncached(p):
        return [board._line_power(p, line) for line in range(6)]

    monkeypatch.setattr(board, "_line_powers", uncached)
    assert golden_v1.compute() == cached
