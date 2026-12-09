import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import intervene as iv  # noqa: E402
from tftrl.actions import Phase, action_mask, decode_round  # noqa: E402
from tftrl.augments import AUGMENT_BY_NAME, tier_mult  # noqa: E402
from tftrl.bots import DEFAULT_LOBBY, make_bots  # noqa: E402
from tftrl.env import OBS_DIM, OBS_SLICES, TFTEnv, encode_obs  # noqa: E402
from tftrl.items import Component  # noqa: E402
from tftrl.lobby import Lobby  # noqa: E402
from tftrl.player import PlayerState  # noqa: E402


def _real_obs(n=40, seed=3):
    """실제 게임의 라운드 결정 관측 (첫 행동만 둬서 진행)."""
    env = TFTEnv(seed=seed)
    obs, info = env.reset()
    out = []
    while len(out) < n:
        if env._decision[0] == Phase.ROUND:
            out.append(obs)
        obs, _, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
        if done:
            obs, info = env.reset()
    return np.stack(out)


def _changed_slices(a, b):
    return {name for name, sl in OBS_SLICES.items() if not np.array_equal(a[..., sl], b[..., sl])}


def test_indices_follow_obs_layout():
    p = PlayerState(pid=0)
    p.components = [Component.AD, Component.AD, Component.AP]
    p.augments = [(AUGMENT_BY_NAME["리롤 도우미"], 1)]
    lobby = Lobby([None] + make_bots(DEFAULT_LOBBY), np.random.default_rng(0))
    o = encode_obs(p, lobby, Phase.ROUND, {})
    assert o[iv.HELPER] == pytest.approx(tier_mult(1)) and o[iv.MOKDON] == 0
    assert o[iv.COMP_AD] == pytest.approx(2 / 5) and o[iv.COMP_AP] == pytest.approx(1 / 5)
    assert all(iv.LINE_OF[a] == decode_round(a).line for a in range(96))


def test_augment_interventions_touch_only_augments():
    obs = _real_obs()
    for fn, idx in [(iv.helper_add, iv.HELPER), (iv.control_mokdon, iv.MOKDON)]:
        sel, out = fn(obs)
        assert sel.any() and np.array_equal(sel, obs[:, idx] == 0)
        assert _changed_slices(obs[sel], out[sel]) == {"augments_held"}
        assert np.all(out[:, idx] == iv.GOLD_TIER)
    sel, out = iv.helper_add(obs)
    sel2, back = iv.helper_remove(out)
    assert sel2.all() and np.array_equal(back[sel], obs[sel])


def test_mats_swap():
    obs = np.zeros((3, OBS_DIM), dtype=np.float32)
    obs[:, iv.COMP_AD] = [0.4, 0.0, 0.2]
    obs[:, iv.COMP_AP] = [0.2, 0.2, 0.2]
    sel, out, sign = iv.mats_swap(obs)
    assert sel.tolist() == [True, True, False]
    assert sign.tolist()[:2] == [1.0, -1.0]  # AD>AP → 교환 후 AP가 많아짐(+)
    assert out[0, iv.COMP_AD] == pytest.approx(0.2) and out[0, iv.COMP_AP] == pytest.approx(0.4)
    assert _changed_slices(obs, out) == {"components"}


def test_contention_plus2_conserves_total():
    obs = _real_obs()
    target = np.arange(len(obs)) % 6
    sel, out = iv.contention_plus2(obs, target)
    assert sel.any() and _changed_slices(obs[sel], out[sel]) == {"line_contention"}
    unit = 1 / 7
    before = np.rint(obs[:, iv.CONT] / unit)
    after = np.rint(out[:, iv.CONT] / unit)
    assert np.array_equal(before.sum(1), after.sum(1))
    rows = np.flatnonzero(sel)
    assert np.all(after[rows, target[rows]] - before[rows, target[rows]] == 2)
    assert np.all(after >= 0)
    assert np.array_equal(out[~sel], obs[~sel])


def test_contention_minus2_mirror():
    obs = np.zeros((2, OBS_DIM), dtype=np.float32)
    obs[:, iv.CONT] = np.array([[3, 0, 1, 1, 2, 0], [1, 0, 2, 2, 2, 0]]) / 7
    sel, out = iv.contention_minus2(obs, np.array([0, 0]))
    assert sel.tolist() == [True, False]  # 두 번째 상태는 그 라인에 1명뿐
    after = np.rint(out[0, iv.CONT] * 7)
    assert after.tolist() == [1, 1, 1, 1, 2, 1] and np.array_equal(out[1], obs[1])
    assert _changed_slices(obs, out) == {"line_contention"}


def test_contention_skips_when_not_enough_others():
    obs = np.zeros((1, OBS_DIM), dtype=np.float32)
    obs[0, iv.CONT.start + 2] = 1 / 7  # 다른 플레이어 1명뿐(그 라인)
    sel, out = iv.contention_plus2(obs, np.array([0]))
    assert not sel[0] and np.array_equal(out, obs)


class _FakeDQN:
    """Q = 리롤 라인 행동 +1, 리롤 도우미 칸이 켜지면 리롤 +2 (민감도 지표 검증용)."""
    device = "cpu"

    def online(self, x):
        import torch
        q = torch.zeros(x.shape[0], 96)
        reroll = torch.as_tensor(iv.LINE_OF // 2 == 0)
        q[:, reroll] = 1.0 + 2.0 * x[:, iv.HELPER:iv.HELPER + 1]
        q[:, ~reroll] = 1.5
        return q


def test_run_interventions_metrics_on_fake_policy(v1):
    obs = _real_obs(20)
    mask = np.stack([action_mask(Phase.ROUND, PlayerState(pid=0), {})] * len(obs))
    states = {"obs": obs, "mask": mask, "game": np.arange(len(obs)) // 5}
    rows = {r["key"]: r for r in iv.run_interventions(_FakeDQN(), states)}
    add = rows["helper_add"]
    assert add["sel"].all()
    assert np.allclose(add["d_hit"], 1.0)  # 4코/고밸류(1.5) → 리롤(1 + 2·1.2)
    assert np.allclose(add["d_gap"], 2 * iv.GOLD_TIER)
    ctl = rows["control_mokdon"]
    assert np.allclose(ctl["d_hit"], 0) and np.allclose(ctl["changed"], 0)
    recs = iv.summarize_run("dqn", 0, list(rows.values()))
    r = next(x for x in recs if x["key"] == "helper_add")
    assert r["d_hit"] == pytest.approx(1.0) and r["n_games"] == 4


def test_clustered_ci_by_game():
    m, h, n = iv.clustered(np.array([1.0, 1.0, 0.0, 0.0]), np.array([0, 0, 1, 1]))
    assert (m, n) == (0.5, 2) and h > 0


def test_paired_vs_dqn(tmp_path):
    for s in iv.SEEDS:
        pd.DataFrame({"game": [0, 1, 2], "placement": [1, 2, 3]}).to_csv(tmp_path / f"main_dqn_s{s}_ranker.csv")
    ad = pd.DataFrame({"game": [0, 1, 2], "placement": [2, 3, 4]})
    pr = iv.paired_vs_dqn(tmp_path, ad)
    assert np.allclose(pr["diff"], 1.0) and np.allclose(pr.dqn_better, 1.0)
