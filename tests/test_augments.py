import numpy as np
import pytest

from tftrl import config
from tftrl.augments import AUGMENTS, active_augments, combat_score, econ_score, sample_tier_pattern, scaled
from tftrl.config import AUG_TIER_PATTERNS, LEVEL_XP, REWARD_TABLES, SHOP_ODDS, STAGE_DAMAGE


def test_fifteen_augments_unique_ids():
    assert len(AUGMENTS) == 15 and len({a.id for a in AUGMENTS}) == 15
    assert AUGMENTS[-1].name == "리롤 뭉치"


def test_econ_augments_balanced():
    econ = [a for a in AUGMENTS if "econ" in a.tags and "hybrid" not in a.tags]
    assert len(econ) >= 4
    assert all(16 <= econ_score(a) <= 22 for a in econ)


def test_combat_score_positive_for_combat_augments():
    assert all(combat_score(a) > 0 for a in AUGMENTS if "combat" in a.tags)


def test_tier_scaling():
    gold = next(a for a in AUGMENTS if a.name == "목돈")
    assert [scaled(gold, t).gold_now for t in (0, 1, 2)] == [13, 22, 34]
    assert scaled(next(a for a in AUGMENTS if a.name == "패배의 미학"), 2).damage_taken_mult == pytest.approx(1 - 0.2 * 1.9)


def test_tier_scaling_int_minimum_and_zero():
    comp = next(a for a in AUGMENTS if a.name == "완성품")  # carry_item_now=1
    assert scaled(comp, 0).carry_item_now == 1 and scaled(comp, 0).gold_now == 0


def test_tiers_disabled(monkeypatch):
    monkeypatch.setattr(config, "AUG_TIERS_ENABLED", False)
    gold = next(a for a in AUGMENTS if a.name == "목돈")
    assert scaled(gold, 2).gold_now == 18


def test_free_reroll_flag(monkeypatch):
    assert len(active_augments()) == 15
    monkeypatch.setattr(config, "FREE_REROLL_AUG_ENABLED", False)
    assert len(active_augments()) == 14 and all(a.name != "리롤 뭉치" for a in active_augments())


def test_tier_patterns_sum_to_one():
    assert abs(sum(p for _, p in AUG_TIER_PATTERNS) - 1) < 1e-9 and len(AUG_TIER_PATTERNS) == 10
    rng = np.random.default_rng(0)
    pats = {sample_tier_pattern(rng) for _ in range(500)}
    assert all(len(p) == 3 and set(p) <= {0, 1, 2} for p in pats)


def test_shop_odds_sum_to_one():
    assert all(abs(sum(v) - 1) < 1e-9 for v in SHOP_ODDS.values())


def test_real_tft_numbers():
    assert LEVEL_XP[7] == 60 and LEVEL_XP[8] == 68 and SHOP_ODDS[9] == [.10, .17, .25, .33, .15]
    assert STAGE_DAMAGE[3] == 6 and STAGE_DAMAGE[4] == 7


def test_reward_tables():
    r = REWARD_TABLES["ranker"]
    assert r == [1.0, 0.7, 0.45, 0.2, -0.35, -0.65, -1.0, -1.4]
    assert abs(sum(REWARD_TABLES["ranker_centered"])) < 1e-9
    assert REWARD_TABLES["ranker_centered"][0] == pytest.approx(1.0 + 0.13125)
