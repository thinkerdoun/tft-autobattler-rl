"""train.py / evaluate.py 스모크: 짧게 실제로 돌려서 산출물 파일과 열을 확인한다."""
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run(script: str, *args) -> str:
    r = subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module", params=["ppo", "dqn"])
def trained(request, tmp_path_factory):
    out = tmp_path_factory.mktemp(request.param)
    run("train.py", "--algo", request.param, "--total-steps", 2048, "--n-envs", 2, "--eval-games", 4, "--out", out)
    return request.param, out


def test_train_outputs(trained):
    algo, out = trained
    for name in ("config.json", "train_log.csv", "eval_curve.csv", "model.pt"):
        assert (out / name).is_file(), name
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["args"]["algo"] == algo and cfg["algo_config"]["total_steps"] == 2048
    if algo == "dqn":
        assert cfg["algo_config"]["train_every"] == 16
    log = read_csv(out / "train_log.csv")
    assert log and list(log[0]) == ["step", "episodes", "mean_placement_100", "top4_rate_100", "loss",
                                    "eps_or_entropy", "wall_time"]
    assert int(log[-1]["step"]) >= 2048
    curve = read_csv(out / "eval_curve.csv")
    assert curve and list(curve[0]) == ["step", "mean_placement", "top4", "win", "bot2"]
    assert int(curve[-1]["step"]) >= 2048
    assert all(1.0 <= float(r["mean_placement"]) <= 8.0 for r in curve)
    assert list((out / "checkpoints").glob("step_*.pt"))


def test_evaluate_trained_model(trained, tmp_path):
    _, out = trained
    dst = tmp_path / "model_eval.csv"
    run("evaluate.py", "--policy", out / "model.pt", "--games", 3, "--out", dst)
    assert len(read_csv(dst)) == 3


def test_evaluate_bot(tmp_path):
    dst = tmp_path / "bot_reroll.csv"
    run("evaluate.py", "--policy", "bot:reroll", "--games", 5, "--out", dst)
    rows = read_csv(dst)
    assert len(rows) == 5
    assert list(rows[0]) == [
        "game", "seed", "placement", "reward_ranker", "augments", "aug_tiers", "aug_tier_sum", "got_free_reroll_aug",
        "aug_econ_sum", "aug_combat_sum", "final_line", "final_dmg", "last_pivot_round", "n_loss_mode_rounds",
        "early_power_pct", "items_ad", "items_ap", "items_def_based", "final_level", "level_at_4_1"]
    for r in rows:
        assert 1 <= int(r["placement"]) <= 8
        assert r["final_line"] == "reroll"  # 리롤 봇 규칙이 에이전트 자리에서 돌았다
        assert 0.0 <= float(r["early_power_pct"]) <= 100.0
        assert len(r["aug_tiers"].split("-")) == len(r["augments"].split(";"))
    decisions = read_csv(tmp_path / "bot_reroll_decisions.csv")
    assert {int(d["game"]) for d in decisions} == set(range(5))
    assert {d["phase"] for d in decisions} >= {"ROUND", "AUGMENT"}


def test_evaluate_is_deterministic(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    run("evaluate.py", "--policy", "bot:fourcost", "--games", 4, "--batch", 4, "--out", a)
    run("evaluate.py", "--policy", "bot:fourcost", "--games", 4, "--batch", 1, "--out", b)
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")


def test_early_power_pct_in_env_info():
    from tftrl.env import TFTEnv
    import numpy as np
    env = TFTEnv(seed=3)
    _, info = env.reset(seed=3)
    done = False
    while not done:
        _, _, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
    pct = info["early_power_pct"]
    assert math.isnan(pct) or 0.0 <= pct <= 100.0
