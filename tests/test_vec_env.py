import numpy as np
import pytest

from tftrl.actions import ACTION_DIM
from tftrl.config import REWARD_TABLES
from tftrl.env import OBS_DIM, TFTEnv
from tftrl.vec_env import DummyVecEnv, SubprocVecEnv, make_vec_env


def _random_actions(masks, rng):
    scores = rng.random(masks.shape)
    scores[~masks] = -1.0
    return scores.argmax(axis=1)


def _rollout(venv, n_steps, seed=0):
    """무작위 유효 행동으로 n_steps 진행. (obs 기록, 종료 info 목록) 반환."""
    rng = np.random.default_rng(seed)
    obs, masks = venv.reset()
    n = venv.n_envs
    assert obs.shape == (n, OBS_DIM) and obs.dtype == np.float32
    assert masks.shape == (n, ACTION_DIM) and masks.dtype == bool
    trace, finished = [obs], []
    for _ in range(n_steps):
        assert masks.any(axis=1).all()
        obs, masks, rewards, dones, infos = venv.step(_random_actions(masks, rng))
        assert obs.shape == (n, OBS_DIM) and masks.shape == (n, ACTION_DIM)
        assert rewards.shape == (n,) and dones.shape == (n,) and dones.dtype == bool
        assert len(infos) == n
        for i in np.flatnonzero(dones):
            finished.append((i, rewards[i], infos[i]))
        assert (rewards[~dones] == 0).all()
        trace.append(obs)
    return np.stack(trace), finished


def _check_finished(finished, reward="ranker"):
    assert len(finished) >= 1
    for _, r, info in finished:
        assert 1 <= info["placement"] <= 8
        assert r == pytest.approx(REWARD_TABLES[reward][info["placement"] - 1])
        assert len(info["episode_log"]) > 0
        assert info["terminal_obs"].shape == (OBS_DIM,)


def test_dummy_vec_env_shapes_and_autoreset():
    with DummyVecEnv(2, {}, base_seed=0) as venv:
        _, finished = _rollout(venv, 500)
    _check_finished(finished)


def test_subproc_vec_env_shapes_and_autoreset():
    with SubprocVecEnv(4, {}, base_seed=0) as venv:
        _, finished = _rollout(venv, 500)
    _check_finished(finished)


def test_subproc_matches_dummy():
    with DummyVecEnv(3, {"lobby": "random"}, base_seed=11) as a, SubprocVecEnv(3, {"lobby": "random"}, base_seed=11) as b:
        ta, fa = _rollout(a, 150, seed=5)
        tb, fb = _rollout(b, 150, seed=5)
    np.testing.assert_array_equal(ta, tb)
    assert [(i, info["placement"]) for i, _, info in fa] == [(i, info["placement"]) for i, _, info in fb]


def test_seed_schedule_per_env():
    """env i의 k번째 에피소드 시드 = base_seed + i + k * n_envs."""
    base, n = 100, 2

    def first_valid_game(seed):
        env = TFTEnv(); _, info = env.reset(seed=seed); done = False
        while not done:
            _, _, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
        return info["placement"], len(info["episode_log"])

    expected = {i: [first_valid_game(base + i + k * n) for k in range(2)] for i in range(n)}
    got = {i: [] for i in range(n)}
    with DummyVecEnv(n, {}, base_seed=base) as venv:
        _, masks = venv.reset()
        while min(len(v) for v in got.values()) < 2:
            _, masks, _, dones, infos = venv.step(masks.argmax(axis=1))
            for i in np.flatnonzero(dones):
                got[i].append((infos[i]["placement"], len(infos[i]["episode_log"])))
    assert {i: v[:2] for i, v in got.items()} == expected


def test_env_kwargs_pass_through():
    with SubprocVecEnv(2, {"reward": "symmetric", "lobby": "reroll", "win_k": 0.5, "bot_noise": 0.1}, base_seed=3) as venv:
        _, finished = _rollout(venv, 200)
    _check_finished(finished, reward="symmetric")


@pytest.mark.parametrize("cls", [DummyVecEnv, SubprocVecEnv])
def test_invalid_action_raises(cls):
    """env의 ValueError가 SubprocVecEnv에서도 부모 프로세스로 전달된다."""
    with cls(2, {}, base_seed=0) as venv:
        venv.reset()
        with pytest.raises(ValueError):
            venv.step(np.array([0, ACTION_DIM]))


def test_make_vec_env_picks_impl():
    a = make_vec_env(1, {}, base_seed=0)
    b = make_vec_env(2, {}, base_seed=0)
    try:
        assert isinstance(a, DummyVecEnv) and isinstance(b, SubprocVecEnv)
    finally:
        a.close(); b.close()
