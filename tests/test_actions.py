import numpy as np
import pytest

from tftrl import config
from tftrl.actions import ACTION_DIM, HOLD_ACTION, Phase, RoundAction, action_mask, decode_round, encode_round
from tftrl.items import Component, Item
from tftrl.player import PlayerState


def test_round_codec_roundtrip():
    assert ACTION_DIM == 96
    assert all(encode_round(decode_round(a)) == a for a in range(96))


def test_decode_example():
    assert decode_round(1 * 48 + 3 * 12 + 5 * 2 + 1) == RoundAction(True, 3, 5, True)


def test_level9_masks_levelup():
    p = PlayerState(pid=0); p.level = 9; m = action_mask(Phase.ROUND, p, {})
    assert not m[48:].any() and m[:48].all()


def test_round_mask_all_valid_below_9():
    assert action_mask(Phase.ROUND, PlayerState(pid=0), {}).all()


def test_augment_mask():
    m = action_mask(Phase.AUGMENT, PlayerState(pid=0), {})
    assert m[:3].all() and m.sum() == 3


def test_craft_mask():
    p = PlayerState(pid=0); p.components = [Component.AD, Component.DEF]
    m = action_mask(Phase.CRAFT, p, {}); assert m[list(Item).index(Item.AD_BRUISER_ITEM)] and m[6] and m.sum() == 2


def test_craft_mask_three_components():
    p = PlayerState(pid=0); p.components = [Component.AD, Component.AD, Component.AP]
    m = action_mask(Phase.CRAFT, p, {})
    assert set(m.nonzero()[0].tolist()) == {list(Item).index(Item.AD_CARRY_ITEM), list(Item).index(Item.HYBRID_ITEM), HOLD_ACTION}


def test_carousel_mask():
    m = action_mask(Phase.CAROUSEL, PlayerState(pid=0), {"carousel_left": [Component.AP, Component.AP]})
    assert m[1] and m.sum() == 1


def test_every_phase_has_valid_action():
    p = PlayerState(pid=0)
    for ph, ctx in [(Phase.ROUND, {}), (Phase.AUGMENT, {}), (Phase.CRAFT, {}), (Phase.CAROUSEL, {"carousel_left": []})]:
        assert action_mask(ph, p, ctx).any()
    p.level = 9; p.items = [Item.TANK_ITEM] * 9; p.components = [Component.AD, Component.AD]
    for ph, ctx in [(Phase.ROUND, {}), (Phase.CRAFT, {})]:
        assert action_mask(ph, p, ctx).any()


# ------------------------------------------------------------------ v2.1(ENV_VERSION=3): PvE 라운드 연패 운영 금지
PVE_ROUNDS = [(1, 2), (1, 3), (1, 4), (2, 7), (3, 7), (5, 7)]
PVP_ROUNDS = [(2, 1), (2, 2), (3, 5), (4, 6), (6, 3)]


@pytest.mark.parametrize("stage,rnd", PVE_ROUNDS)
def test_v3_pve_round_masks_loss_mode(v3, stage, rnd):
    for level in (2, 9):
        p = PlayerState(pid=0); p.level = level
        m = action_mask(Phase.ROUND, p, {"stage": stage, "round": rnd})
        assert not any(m[a] for a in range(ACTION_DIM) if decode_round(a).loss_mode)
        # 레벨업·리롤·라인 선택은 그대로
        assert all(m[a] == (not decode_round(a).level_up or level < 9) for a in range(ACTION_DIM)
                   if not decode_round(a).loss_mode)


@pytest.mark.parametrize("stage,rnd", PVP_ROUNDS)
def test_v3_pvp_round_allows_loss_mode(v3, stage, rnd):
    assert action_mask(Phase.ROUND, PlayerState(pid=0), {"stage": stage, "round": rnd}).all()


@pytest.mark.parametrize("version", [1, 2])
def test_v1_v2_pve_round_allows_loss_mode(monkeypatch, version):
    monkeypatch.setattr(config, "ENV_VERSION", version)
    for stage, rnd in PVE_ROUNDS:
        assert action_mask(Phase.ROUND, PlayerState(pid=0), {"stage": stage, "round": rnd}).all()


def test_v3_lobby_never_uses_loss_mode_on_pve(v3):
    """봇 로비(무작위 봇 포함)에서 PvE 라운드 결정의 연패 운영은 0, PvP에서는 쓰일 수 있다."""
    from tftrl.bots import RandomBot
    from tftrl.lobby import SCHEDULE, Lobby
    kinds = {(s, r): k for s, r, k in SCHEDULE}
    seen = {"pve": 0, "pvp": 0}
    orig = Lobby._apply_round

    def spy(self, p, ra):
        seen[kinds[(self.stage, self.round)]] += int(ra.loss_mode)
        orig(self, p, ra)

    Lobby._apply_round = spy
    try:
        for seed in range(3):
            Lobby([RandomBot() for _ in range(8)], np.random.default_rng(seed)).run_to_end()
    finally:
        Lobby._apply_round = orig
    assert seen["pve"] == 0 and seen["pvp"] > 0
