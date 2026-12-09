import numpy as np
import pytest

from tftrl.combat import loss_damage, resolve_pve, resolve_pvp, win_prob
from tftrl.player import LINE_TARGETS, PlayerState


def _player(pid, line=2, copies=3, level=6):
    p = PlayerState(pid=pid); p.line, p.level = line, level
    for uid in LINE_TARGETS[line]:
        p.copies[uid] = copies
    return p


def test_win_prob_symmetric_and_k():
    assert win_prob(1, 1, 3) == 0.5 and win_prob(1.5, 1, 3) == pytest.approx(1.5**3 / (1.5**3 + 1))
    assert win_prob(0, 0, 3) == 0.5 and win_prob(1, 0, 3) == 1.0


def test_loss_damage_scales_with_winner_level():
    assert loss_damage(2, 10, 0.1, 4) == 2 + 4 and loss_damage(2, 10, 9.99, 4) == 2 + 1
    assert loss_damage(4, 10, 5, 8) > loss_damage(4, 10, 5, 4)


def test_loss_damage_grows_with_stage():
    assert loss_damage(5, 10, 5, 7) > loss_damage(2, 10, 5, 7)


def test_resolve_pvp_updates_state():
    rng = np.random.default_rng(0)
    a, b = _player(0, copies=3), _player(1, copies=1)
    a.streak, b.streak = 2, 1
    w = resolve_pvp(a, b, 3, 3.0, rng)
    winner, loser = (a, b) if w == 0 else (b, a)
    assert winner.hp == 100 and loser.hp < 100 and winner.gold == 1
    assert winner.streak >= 1 and loser.streak == -1


def test_damage_taken_mult(v1):
    from tftrl.augments import AUGMENT_BY_NAME
    from tftrl.player import apply_augment
    hits_plain, hits_aug = [], []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        a, b = _player(0, copies=3), PlayerState(pid=1)  # b: 빈 보드 → 항상 패배
        resolve_pvp(a, b, 5, 3.0, rng); hits_plain.append(100 - b.hp)
        c = PlayerState(pid=2); apply_augment(c, AUGMENT_BY_NAME["패배의 미학"], 1, rng); c.gold = 0
        resolve_pvp(_player(0, copies=3), c, 5, 3.0, rng); hits_aug.append(100 - c.hp)
    assert np.mean(hits_aug) < np.mean(hits_plain)


def test_ghost_does_not_hurt_original():
    for seed in range(50):
        rng = np.random.default_rng(seed)
        a, b = _player(0, copies=1), _player(1, copies=3)
        b.streak = 3; gold_b = b.gold
        resolve_pvp(a, b, 4, 3.0, rng, ghost=True)
        assert b.hp == 100 and b.streak == 3 and b.gold == gold_b


def test_resolve_pve_drops():
    rng = np.random.default_rng(0)
    strong = _player(0, copies=3, line=4, level=9)
    for _ in range(20):
        assert resolve_pve(strong, (1, 2), 3.0, rng)
    assert len(strong.components) == 20 and strong.hp == 100
    p = _player(1, copies=3, line=4, level=9)
    resolve_pve(p, (1, 4), 3.0, rng); assert len(p.components) == 2
    weak = PlayerState(pid=2)
    n_win = sum(resolve_pve(weak, (6, 7), 3.0, rng) for _ in range(200))
    assert n_win == 0 and 60 < len(weak.components) < 140 and weak.hp == 100
