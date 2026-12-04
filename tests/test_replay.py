"""리플레이 기록기 검증 (설계 문서 "검증"): 결정성, evaluate.py와 같은 최종 순위, 스냅샷 = 이벤트 누적."""
import importlib.util
import json
from pathlib import Path

import pytest

from tftrl import lobby as lobby_mod
from tftrl import player as player_mod
from tftrl.replay import make_policy, record_game

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "runs" / "pilot3_dqn" / "model.pt"


def _evaluate_module():
    spec = importlib.util.spec_from_file_location("evaluate_script", ROOT / "scripts" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def evaluate():
    return _evaluate_module()


@pytest.fixture(scope="module")
def bot_replay():
    return record_game(make_policy("bot:fasthv"), seed=7, policy_name="bot:fasthv")


def test_deterministic(bot_replay):
    again = record_game(make_policy("bot:fasthv"), seed=7, policy_name="bot:fasthv")
    assert json.dumps(again, sort_keys=True) == json.dumps(bot_replay, sort_keys=True)


def test_patches_restored():
    """기록이 끝나면 시뮬레이터 함수가 원래대로 돌아와야 한다 (다른 코드에 영향 없음)."""
    before = (lobby_mod.grant_income, lobby_mod.shop_and_buy, player_mod.shop_and_buy, player_mod._buy,
              lobby_mod.Lobby._decide, lobby_mod.Lobby.__init__)
    record_game(make_policy("bot:reroll"), seed=3, policy_name="bot:reroll")
    after = (lobby_mod.grant_income, lobby_mod.shop_and_buy, player_mod.shop_and_buy, player_mod._buy,
             lobby_mod.Lobby._decide, lobby_mod.Lobby.__init__)
    assert before == after


@pytest.mark.parametrize("spec,seeds", [("bot:fasthv", [7, 11, 12]), ("bot:highvalue", [5, 21])])
def test_placement_matches_evaluate(evaluate, spec, seeds):
    for seed in seeds:
        games, _ = evaluate.play_games(evaluate.make_policy(spec), 1, seed, {"lobby": "default"}, batch=1,
                                       keep_decisions=False)
        rep = record_game(make_policy(spec), seed=seed, policy_name=spec)
        assert rep["result"]["placements"][0] == games[0]["placement"], seed
        assert sorted(rep["result"]["placements"]) == list(range(1, 9))


@pytest.mark.skipif(not MODEL.is_file(), reason="pilot3 DQN model not available")
def test_placement_matches_evaluate_dqn(evaluate):
    agent_act = evaluate.make_policy(str(MODEL), "cpu")
    games, _ = evaluate.play_games(agent_act, 2, 100, {"lobby": "default"}, batch=1, keep_decisions=False)
    act = make_policy(str(MODEL), device="cpu")
    for g in games:
        rep = record_game(act, seed=g["seed"], policy_name="dqn")
        assert rep["result"]["placements"][0] == g["placement"]


def _check_segment(start: list[dict], events: list[dict], end: list[dict]) -> None:
    gold = {s["pid"]: s["gold"] for s in start}
    hp = {s["pid"]: s["hp"] for s in start}
    for e in events:
        for pid, dg, dh in e.get("fx", []):
            gold[pid] += dg
            hp[pid] += dh
        if "g" in e:  # 이벤트가 적어 둔 행동 후 골드도 누적과 같아야 한다
            assert e["g"] == gold[e["p"]], e
    for s in end:
        assert gold[s["pid"]] == s["gold"], (s["pid"], "gold")
        assert hp[s["pid"]] == s["hp"], (s["pid"], "hp")


def test_snapshots_match_event_sums(bot_replay):
    rounds = bot_replay["rounds"]
    for i, r in enumerate(rounds):
        end = rounds[i + 1]["start"] if i + 1 < len(rounds) else bot_replay["result"]["final"]
        if r["combat"] is None:
            _check_segment(r["start"], r["events"], end)
        else:
            k = r["combat_at"]
            _check_segment(r["start"], r["events"][:k], r["combat"])
            _check_segment(r["combat"], r["events"][k:], end)


def test_structure(bot_replay):
    meta = bot_replay["meta"]
    assert meta["seed"] == 7 and len(meta["players"]) == 8 and len(meta["units"]) == 30
    assert bot_replay["rounds"][0]["stage"] == 1 and bot_replay["rounds"][0]["round"] == 2
    kinds = {e["t"] for r in bot_replay["rounds"] for e in r["events"]}
    for k in ("income", "shop", "buy", "decision", "pvp", "pve", "augment", "carousel", "eliminate"):
        assert k in kinds, k
    # 증강 선택 3번(생존자 전원), 탈락 7명
    picks = [(i, e["p"]) for i, r in enumerate(bot_replay["rounds"]) for e in r["events"] if e["t"] == "augment"]
    assert len(set(picks)) == len(picks) and len({i for i, _ in picks}) == 3
    elim = [p for r in bot_replay["rounds"] for e in r["events"] if e["t"] == "eliminate" for p in e["pids"]]
    assert len(elim) == 7
