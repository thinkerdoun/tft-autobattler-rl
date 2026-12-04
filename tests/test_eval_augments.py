"""scripts/eval_augments.py: evaluate.py와 같은 판 집합에서 제시 증강·선택을 기록하는지."""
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


ea = _load("eval_augments")
ev = _load("evaluate")


def test_same_games_and_chosen_matches_final_augments():
    orig = ea.ev.game_row
    rows = ea.run("bot:reroll", "default", 6, 777, 3.0, 4, "cpu")
    assert ea.ev.game_row is orig  # 패치는 실행 중에만
    games, _ = ev.play_games(ev.make_policy("bot:reroll"), 6, 777, {"lobby": "default", "win_k": 3.0}, batch=4,
                             keep_decisions=False)
    assert [r["placement"] for r in rows] == [g["placement"] for g in games]
    assert set(rows[0]) == set(ea.FIELDS)
    for r, g in zip(rows, games):
        chosen = [r[f"chosen_{k}"] for k in ("21", "32", "42") if r[f"chosen_{k}"] != ""]
        assert chosen == [a for a in g["augments"].split(";") if a]  # 고른 순서 = 최종 보유 순서
        for k in ("21", "32", "42"):
            if r[f"chosen_{k}"]:
                offers = r[f"offers_{k}"].split(";")
                assert len(set(offers)) == 3 and r[f"chosen_{k}"] in offers
                assert r[f"tier_{k}"] in (0, 1, 2)


def test_default_out():
    assert ea.default_out("runs/main_dqn_s0_ranker/model.pt") == Path("results/eval/main_dqn_s0_ranker__augments.csv")
    assert ea.default_out("bot:reroll") == Path("results/eval/bot_reroll__augments.csv")
