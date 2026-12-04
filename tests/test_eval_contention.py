"""scripts/eval_contention.py: evaluate.py와 같은 판 집합에서 체크포인트별 경합을 기록하는지."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ec = _load("eval_contention")
ev = _load("evaluate")


def test_same_games_as_evaluate_and_counts():
    from tftrl.lobby import Lobby
    orig = Lobby.apply_agent_action
    rows = ec.run("bot:fourcost", "default", 6, 777, 3.0, 4, "cpu")
    assert Lobby.apply_agent_action is orig  # 패치는 실행 중에만
    games, _ = ev.play_games(ev.make_policy("bot:fourcost"), 6, 777, {"lobby": "default", "win_k": 3.0}, batch=4,
                             keep_decisions=False)
    assert [r["placement"] for r in rows] == [g["placement"] for g in games]
    assert [r["seed"] for r in rows] == list(range(777, 783))
    assert set(rows[0]) == set(ec.FIELDS)
    for r in rows:
        for cp in ("32", "41", "51"):
            if r[f"others_line_{cp}"] == "":
                assert r[f"chosen_line_{cp}"] == ""
                continue
            counts = [int(x) for x in r[f"others_line_{cp}"].split(";")]
            assert len(counts) == 6 and 0 < sum(counts) <= 7
            assert r[f"chosen_line_{cp}"] in range(6)
            assert r[f"chosen_line_{cp}"] // 2 == 1  # 4코봇은 항상 4코 라인


def test_default_out():
    assert ec.default_out("runs/main_dqn_s0_ranker/model.pt") == Path("results/eval/main_dqn_s0_ranker__contention.csv")
    assert ec.default_out("bot:reroll") == Path("results/eval/bot_reroll__contention.csv")
