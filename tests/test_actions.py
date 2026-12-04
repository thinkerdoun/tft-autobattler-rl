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
