import numpy as np

from tftrl.actions import Phase, action_mask, decode_round
from tftrl.augments import AUGMENT_BY_NAME, scaled
from tftrl.bots import (
    DEFAULT_LOBBY, LOBBIES, FastHighValueBot, FourCostBot, HighValueBot, RandomBot, RerollBot, carry_dmg, in_danger,
    make_bots, sample_random_lobby,
)
from tftrl.lobby import Lobby
from tftrl.items import Component, Item
from tftrl.player import PlayerState

RNG = np.random.default_rng(0)


def _round(bot, p, stage, rnd):
    ctx = {"stage": stage, "round": rnd}
    return decode_round(bot.act(Phase.ROUND, p, ctx, action_mask(Phase.ROUND, p, ctx), RNG))


def _offers(*names, tier=1):
    return {"stage": 2, "round": 1, "offers": [scaled(AUGMENT_BY_NAME[n], tier) for n in names], "tier": tier}


def test_lobby_definitions():
    assert DEFAULT_LOBBY == ["reroll", "reroll", "fourcost", "fourcost", "highvalue", "fasthv", "fasthv"]
    assert LOBBIES["random"] is None and LOBBIES["reroll"] == ["reroll"] * 6 + ["random"]
    assert LOBBIES["fasthv"] == ["fasthv"] * 6 + ["random"]
    assert all(len(v) == 7 for v in LOBBIES.values() if v is not None)
    assert [type(b) for b in make_bots(["reroll", "fourcost", "highvalue", "fasthv", "random"])] == [
        RerollBot, FourCostBot, HighValueBot, FastHighValueBot, RandomBot]


def test_sample_random_lobby():
    rng = np.random.default_rng(1)
    lobbies = [sample_random_lobby(rng) for _ in range(200)]
    assert all(len(lb) == 7 and lb.count("random") <= 1 for lb in lobbies)
    frac_random = np.mean(["random" in lb for lb in lobbies])
    assert 0.35 < frac_random < 0.65
    assert len({tuple(lb) for lb in lobbies}) > 20
    assert {n for lb in lobbies for n in lb} == {"reroll", "fourcost", "highvalue", "fasthv", "random"}


def test_carry_dmg():
    p = PlayerState(pid=0)
    assert carry_dmg(p) == 0
    p.components = [Component.AP, Component.AP, Component.AD]; assert carry_dmg(p) == 1
    p.components = [Component.AD]; p.items = [Item.AP_CARRY_ITEM]; assert carry_dmg(p) == 1
    p.items = []; p.components = [Component.AD, Component.AP]; p.line = 1
    assert carry_dmg(p) == 1  # 동률이면 현재 유지


def test_augment_choice():
    p = PlayerState(pid=0)
    ctx = _offers("목돈", "리롤 도우미", "리롤 뭉치")
    assert RerollBot().act(Phase.AUGMENT, p, ctx, action_mask(Phase.AUGMENT, p, ctx), RNG) == 2
    ctx = _offers("목돈", "강화", "금고")
    assert FourCostBot().act(Phase.AUGMENT, p, ctx, action_mask(Phase.AUGMENT, p, ctx), RNG) == 1
    ctx = _offers("강화", "금고", "큰 그림")
    assert HighValueBot().act(Phase.AUGMENT, p, ctx, action_mask(Phase.AUGMENT, p, ctx), RNG) == 2
    ctx = _offers("강화", "금고", "재료 꾸러미")
    assert HighValueBot().act(Phase.AUGMENT, p, ctx, action_mask(Phase.AUGMENT, p, ctx), RNG) == 1


def test_craft_priority():
    p = PlayerState(pid=0)
    p.components = [Component.AD, Component.AD, Component.DEF]
    m = action_mask(Phase.CRAFT, p, {})
    assert RerollBot().act(Phase.CRAFT, p, {}, m, RNG) == list(Item).index(Item.AD_CARRY_ITEM)
    p.components = [Component.AD, Component.AP]
    assert RerollBot().act(Phase.CRAFT, p, {}, action_mask(Phase.CRAFT, p, {}), RNG) == 6  # 범용템만 가능 → 보류
    p.components = [Component.DEF, Component.DEF, Component.AP]
    assert RerollBot(dmg=1).act(Phase.CRAFT, p, {}, action_mask(Phase.CRAFT, p, {}), RNG) == list(Item).index(Item.AP_BRUISER_ITEM)


def test_carousel_choice():
    p = PlayerState(pid=0); p.components = [Component.AP]
    ctx = {"carousel_left": [Component.AD, Component.AP, Component.DEF]}
    assert FourCostBot().act(Phase.CAROUSEL, p, ctx, action_mask(Phase.CAROUSEL, p, ctx), RNG) == 1
    ctx = {"carousel_left": [Component.AD, Component.DEF]}
    assert FourCostBot().act(Phase.CAROUSEL, p, ctx, action_mask(Phase.CAROUSEL, p, ctx), RNG) == 2
    ctx = {"carousel_left": [Component.AD]}
    assert FourCostBot().act(Phase.CAROUSEL, p, ctx, action_mask(Phase.CAROUSEL, p, ctx), RNG) == 0


def test_level_curve_and_rolls():
    p = PlayerState(pid=0); p.level, p.gold = 3, 30
    ra = _round(RerollBot(), p, 2, 1); assert ra.level_up and ra.roll_mode == 0 and ra.line // 2 == 0
    p.level = 5; ra = _round(RerollBot(), p, 3, 2); assert ra.level_up and ra.roll_mode == 1
    p.level = 6; ra = _round(RerollBot(), p, 3, 5); assert not ra.level_up
    p.level = 7; ra = _round(FourCostBot(), p, 4, 2); assert ra.level_up and ra.roll_mode == 2 and ra.line // 2 == 1
    p.level = 7; ra = _round(FourCostBot(), p, 3, 6); assert not ra.level_up and ra.roll_mode == 0
    p.level = 8; ra = _round(FourCostBot(), p, 5, 1); assert ra.roll_mode == 1
    p.level = 8; ra = _round(HighValueBot(), p, 5, 2); assert ra.level_up and ra.roll_mode == 0 and ra.line // 2 == 2
    p.level = 9; ra = _round(HighValueBot(), p, 5, 3); assert not ra.level_up and ra.roll_mode == 3


def test_highvalue_loss_mode_stage2_only(v1):
    p = PlayerState(pid=0)
    assert _round(HighValueBot(), p, 2, 2).loss_mode and not _round(HighValueBot(), p, 3, 1).loss_mode
    assert not _round(RerollBot(), p, 2, 2).loss_mode


def test_danger_state():
    p = PlayerState(pid=0); p.hp = 2 * (6 + 5)  # 스테이지 2: 다음 스테이지 피해 6
    assert in_danger(p, 2)
    p.level = 5
    ra = _round(HighValueBot(), p, 2, 3); assert ra.roll_mode == 2 and not ra.loss_mode
    ra = _round(RerollBot(), p, 2, 3); assert ra.roll_mode == 2
    p.level = 7; ra = _round(FourCostBot(), p, 4, 1); assert ra.level_up and ra.roll_mode == 2
    p.hp = 60; assert not in_danger(p, 2)


def test_random_bot_uses_mask():
    p = PlayerState(pid=0); p.components = [Component.AD, Component.DEF]
    m = action_mask(Phase.CRAFT, p, {})
    assert all(m[RandomBot().act(Phase.CRAFT, p, {}, m, np.random.default_rng(s))] for s in range(50))


def test_fasthv_rules():
    p = PlayerState(pid=0); p.level, p.gold = 3, 30
    ra = _round(FastHighValueBot(), p, 2, 1); assert ra.level_up and ra.roll_mode == 0 and ra.line // 2 == 0
    assert not ra.loss_mode
    p.level = 7; ra = _round(FastHighValueBot(), p, 3, 5); assert not ra.level_up and ra.line // 2 == 1
    ra = _round(FastHighValueBot(), p, 4, 1); assert ra.level_up and ra.roll_mode == 0 and ra.line // 2 == 1
    p.level = 8; ra = _round(FastHighValueBot(), p, 4, 5); assert ra.level_up and ra.roll_mode == 0
    ra = _round(FastHighValueBot(), p, 4, 7); assert ra.roll_mode == 2 and ra.line // 2 == 2
    p.level = 9; ra = _round(FastHighValueBot(), p, 6, 1); assert not ra.level_up and ra.roll_mode == 3
    ctx = _offers("리롤 뭉치", "강화", "패배의 미학")
    assert FastHighValueBot().act(Phase.AUGMENT, p, ctx, action_mask(Phase.AUGMENT, p, ctx), RNG) == 2


class _CheckedFastHV(FastHighValueBot):
    """마스크 밖 행동이 없는지 확인하고 4-1 전투 레벨(4-1 이후 첫 결정 시점 레벨)을 기록."""
    def __init__(self, log):
        super().__init__()
        self.log = log

    def act(self, phase, p, ctx, mask, rng):
        a = super().act(phase, p, ctx, mask, rng)
        assert mask[a]
        if (ctx["stage"], ctx["round"]) > (4, 1) and "lvl41" not in self.log:
            self.log["lvl41"] = p.level
        return a


def test_fasthv_masked_and_level8_at_4_1():
    reached = 0
    for g in range(100):
        log = {}
        lob = Lobby([_CheckedFastHV(log)] + make_bots(DEFAULT_LOBBY), np.random.default_rng([7, g]))
        lob.run_to_end()
        reached += log.get("lvl41", 0) >= 8
    assert reached >= 40


# ------------------------------------------------------------------ AdaptiveBot (수정 A5)
class _FakeLobby:
    def __init__(self, players):
        self.players = players


def _held(*names):
    return [(scaled(AUGMENT_BY_NAME[n], 1), 1) for n in names]


def _others(lines):
    return [PlayerState(pid=i + 1, line=ln) for i, ln in enumerate(lines)]


def test_adaptive_registered():
    from tftrl.bots import BOT_TYPES, AdaptiveBot
    assert BOT_TYPES["adaptive"] is AdaptiveBot and "adaptive" not in DEFAULT_LOBBY


def test_adaptive_kind_rules():
    from tftrl.bots import AdaptiveBot
    p = PlayerState(pid=0)
    bot = AdaptiveBot(_FakeLobby([p] + _others([])))
    assert bot.choose_line(p) // 2 == 1  # 증강 없음 → 4코
    for names, kind in [(("리롤 도우미",), 0), (("리롤 뭉치",), 0), (("이자 확장",), 2), (("큰 그림",), 2),
                        (("큰 그림", "리롤 도우미"), 0), (("목돈", "강화"), 1)]:
        p.augments = _held(*names)
        assert bot.choose_line(p) // 2 == kind, names
    p.augments = _held("이자 확장"); p.level, p.gold = 8, 50
    ra = _round(bot, p, 5, 2)
    assert ra.line // 2 == 2 and ra.level_up and ra.roll_mode == 0  # 고밸류봇 레벨 곡선(5-2 L9)


def test_adaptive_carry_and_contention():
    from tftrl.bots import AdaptiveBot
    p = PlayerState(pid=0)
    lobby = _FakeLobby([p] + _others([3, 3, 3, 2]))  # 4코 AP 3명, 4코 AD 1명
    bot = AdaptiveBot(lobby)
    p.components = [Component.AP, Component.AP]  # 차 2 → 재료 우선(경합 무시)
    assert bot.choose_line(p) == 3
    p.components = [Component.AP]  # 차 1 → 덜 붐비는 AD
    assert bot.choose_line(p) == 2
    lobby.players[1].alive = lobby.players[2].alive = False  # 4코 AP 1명 = AD 1명 → carry_dmg(AP)
    assert bot.choose_line(p) == 3
    p.components = [Component.AD]; p.items = [Item.AP_CARRY_ITEM]  # AD 1 vs AP 2 → 차 1, 동률 경합 → AP
    assert bot.choose_line(p) == 3


def test_adaptive_requires_lobby_for_contention():
    import pytest
    from tftrl.bots import AdaptiveBot
    p = PlayerState(pid=0)
    with pytest.raises(RuntimeError):
        AdaptiveBot().choose_line(p)


class _CheckedAdaptive:
    def __init__(self):
        from tftrl.bots import AdaptiveBot
        self.bot, self.n = AdaptiveBot(), 0

    def act(self, phase, p, ctx, mask, rng):
        a = self.bot.act(phase, p, ctx, mask, rng)
        assert mask[a]
        self.n += 1
        return a


def test_adaptive_masked_full_games():
    for g in range(20):
        agent = _CheckedAdaptive()
        lob = Lobby([agent] + make_bots(DEFAULT_LOBBY), np.random.default_rng([11, g]))
        agent.bot.lobby = lob
        lob.run_to_end()
        assert agent.n > 0 and sorted(lob.placements().values()) == list(range(1, 9))


def test_adaptive_rv2_rules():
    from tftrl.bots import BOT_TYPES, AdaptiveBot, AdaptiveRv2Bot
    assert BOT_TYPES["adaptive_rv2"] is AdaptiveRv2Bot and BOT_TYPES["adaptive"] is AdaptiveBot
    p = PlayerState(pid=0)
    bot = AdaptiveRv2Bot(_FakeLobby([p] + _others([])))
    for names, kind in [((), 1), (("리롤 도우미",), 0), (("리롤 뭉치",), 1), (("이자 확장",), 1), (("큰 그림",), 1)]:
        p.augments = _held(*names)
        assert bot.choose_line(p) // 2 == kind, names
    p.augments = _held("이자 확장")
    assert AdaptiveBot(bot.lobby).choose_line(p) // 2 == 2  # 기존 adaptive 규칙은 그대로


def test_adaptive_rv2_masked_full_games():
    from tftrl.bots import AdaptiveRv2Bot

    class _Checked(AdaptiveRv2Bot):
        n = 0

        def act(self, phase, p, ctx, mask, rng):
            a = super().act(phase, p, ctx, mask, rng)
            assert mask[a]
            self.n += 1
            return a

    for g in range(20):
        agent = _Checked()
        lob = Lobby([agent] + make_bots(DEFAULT_LOBBY), np.random.default_rng([13, g]))
        agent.lobby = lob
        lob.run_to_end()
        assert agent.n > 0 and sorted(lob.placements().values()) == list(range(1, 9))
