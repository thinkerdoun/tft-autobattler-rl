import copy
from collections import defaultdict

import numpy as np

import tftrl.lobby as lobby_mod
from tftrl.actions import Phase
from tftrl.bots import RandomBot, make_bots
from tftrl.config import POOL_SIZE
from tftrl.lobby import AUGMENT_ROUNDS, SCHEDULE, Lobby
from tftrl.player import buy_xp_to_next_level
from tftrl.units import UNITS

ALL_BOTS = ["reroll", "reroll", "fourcost", "fourcost", "highvalue", "highvalue", "random", "random"]


def bot_lobby(seed, names=ALL_BOTS, **kw):
    return Lobby(make_bots(names), np.random.default_rng(seed), **kw)


def test_schedule_shape():
    assert SCHEDULE[0] == (1, 2, "pve") and (1, 1) not in [(s, r) for s, r, _ in SCHEDULE]
    assert SCHEDULE[-1][:2] == (7, 6) and len(SCHEDULE) == 3 + 6 * 7 - 1
    kinds = {(s, r): k for s, r, k in SCHEDULE}
    assert kinds[(3, 4)] == "carousel" and kinds[(4, 7)] == "pve" and kinds[(5, 5)] == "pvp"
    assert AUGMENT_ROUNDS == [(2, 1), (3, 2), (4, 2)]


def test_full_bot_game_placements_and_pool():
    lob = bot_lobby(0)
    pl = lob.run_to_end()
    assert sorted(pl.values()) == list(range(1, 9))
    total = lob.pool.remaining + sum(p.copies for p in lob.players)
    assert all(total[u.id] == POOL_SIZE[u.cost] for u in UNITS)
    assert all(p.gold >= 0 for p in lob.players)


def test_simultaneous_elimination_ranks():
    lob = bot_lobby(1)
    lob.players[1].hp, lob.players[2].hp = -4, -1
    lob.resolve_eliminations({p.pid: 50 for p in lob.players} | {1: 3, 2: 5})
    pl = lob.placements()
    assert pl[1] == 8 and pl[2] == 7  # 시작 체력 3 < 5 → 하위
    assert not lob.players[1].alive and not lob.players[2].alive
    assert lob.players[1].copies.sum() == 0
    # 다음 라운드에 또 2명 탈락: 남은 6명 기준 하위 순위(6, 5)
    lob.players[3].hp, lob.players[4].hp = 0, -10
    lob.resolve_eliminations({3: 10, 4: 12})
    assert lob.placements()[3] == 6 and lob.placements()[4] == 5


def test_simultaneous_elimination_tie_is_random():
    seen = set()
    for seed in range(30):
        lob = bot_lobby(seed)
        lob.players[1].hp, lob.players[2].hp = -1, -1
        lob.resolve_eliminations({1: 4, 2: 4})
        seen.add(lob.placements()[1])
    assert seen == {7, 8}


def test_game_ends_at_final_round():
    lob = bot_lobby(2)
    for p in lob.players:
        p.hp = 10 ** 6
    pl = lob.run_to_end()
    assert (lob.stage, lob.round) == (7, 6) and sorted(pl.values()) == list(range(1, 9))
    hp = {p.pid: p.hp for p in lob.players}
    assert all(pl[i] < pl[j] for i in hp for j in hp if hp[i] > hp[j])


def test_odd_players_ghost(monkeypatch):
    lob = bot_lobby(3)
    for pid in (5, 6, 7):
        lob.players[pid].alive = False
    calls = []
    real = lobby_mod.resolve_pvp

    def spy(a, b, stage, k, rng, ghost=False):
        before = (b.hp, b.streak, b.gold)
        w = real(a, b, stage, k, rng, ghost=ghost)
        calls.append((a.pid, b.pid, ghost, before, (b.hp, b.streak, b.gold)))
        return w

    monkeypatch.setattr(lobby_mod, "resolve_pvp", spy)
    lob.run_pvp(3)
    assert len(calls) == 3 and sum(c[2] for c in calls) == 1
    real_roles = [c[0] for c in calls] + [c[1] for c in calls if not c[2]]
    assert sorted(real_roles) == [0, 1, 2, 3, 4]
    ghost_call = next(c for c in calls if c[2])
    assert ghost_call[3] == ghost_call[4]  # 고스트 원본 상태 불변


class CheckingPolicy:
    def __init__(self, inner):
        self.inner, self.n = inner, 0

    def act(self, phase, p, ctx, mask, rng):
        a = self.inner.act(phase, p, ctx, mask, rng)
        assert mask[a], (type(self.inner).__name__, phase, a)
        self.n += 1
        return a


def test_bots_only_choose_masked_actions():
    total = 0
    for seed in range(100):
        pols = [CheckingPolicy(b) for b in make_bots(ALL_BOTS)]
        lob = Lobby(pols, np.random.default_rng(seed), bot_noise=0.1 if seed % 2 else 0.0)
        pl = lob.run_to_end()
        assert sorted(pl.values()) == list(range(1, 9))
        total += sum(c.n for c in pols)
    assert total > 100 * 8 * 30


def _agent_action(phase, ctx, mask, p):
    if phase == Phase.ROUND:
        return 0  # 레벨업 안 함, 리롤 안 함, 라인 0, 전력
    if phase == Phase.AUGMENT:
        return next(i for i, a in enumerate(ctx["offers"]) if a.xp_now == 0 and a.gold_now == 0)
    if phase == Phase.CRAFT:
        return 6
    return int(np.flatnonzero(mask)[0])


def test_no_stage1_carousel_and_level4_at_2_1():
    assert (1, 1) not in [(s, r) for s, r, _ in SCHEDULE]
    lob = Lobby([None] + make_bots(ALL_BOTS[:7]), np.random.default_rng(5))
    seen = {}
    while (d := lob.next_decision()) is not None:
        phase, ctx = d
        p = lob.players[0]
        seen.setdefault((lob.stage, lob.round, phase), (p.level, p.xp, copy.deepcopy(p)))
        if (lob.stage, lob.round) > (2, 1):
            break
        lob.apply_agent_action(_agent_action(phase, ctx, lob.current_mask, p))
    assert seen[(1, 4, Phase.ROUND)][:2] == (3, 2)      # 1-4 종료 시점: 레벨 3, XP 2
    assert seen[(2, 1, Phase.AUGMENT)][:2] == (3, 2)    # 증강은 2-1 수입·XP 전에 제시
    assert seen[(2, 1, Phase.ROUND)][:2] == (3, 4)      # 2-1 시작: XP 4
    q = seen[(2, 1, Phase.ROUND)][2]
    q.gold = 4
    buy_xp_to_next_level(q)
    assert q.level == 4                                 # XP 1회 구매로 레벨 4


def test_lobby_wide_augment_tier():
    for seed in range(10):
        lob = bot_lobby(seed)
        lob.run_to_end()
        by_round = defaultdict(set)
        pids = defaultdict(set)
        for rec in lob.augment_offers:
            by_round[(rec["stage"], rec["round"])].add(rec["tier"])
            pids[(rec["stage"], rec["round"])].add(rec["pid"])
            assert len(set(rec["offers"])) == 3
        assert all(len(t) == 1 for t in by_round.values())
        for i, r in enumerate(AUGMENT_ROUNDS):
            if r in by_round:
                assert by_round[r] == {lob.tier_pattern[i]}
        assert len(pids[(2, 1)]) == 8
        for p in lob.players:  # 같은 증강 중복 없음
            ids = [a.id for a, _ in p.augments]
            assert len(ids) == len(set(ids))


def test_bot_noise_applied_only_to_bots():
    lob = Lobby([None] + [RandomBot() for _ in range(7)], np.random.default_rng(0), bot_noise=0.1)
    assert lob.players[0].power_noise == 1.0
    assert all(p.power_noise != 1.0 for p in lob.players[1:])
    lob2 = Lobby([None] + [RandomBot() for _ in range(7)], np.random.default_rng(0))
    assert all(p.power_noise == 1.0 for p in lob2.players)


def test_agent_log_records_decisions():
    lob = Lobby([None] + make_bots(ALL_BOTS[:7]), np.random.default_rng(6))
    n = 0
    while (d := lob.next_decision()) is not None:
        lob.apply_agent_action(_agent_action(d[0], d[1], lob.current_mask, lob.players[0]))
        n += 1
    assert len(lob.log) == n and 0 in lob.placements()
    keys = {"stage", "round", "phase", "action", "gold", "hp", "level", "line", "items", "augments", "board_power"}
    assert keys <= set(lob.log[0])
