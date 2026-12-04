import numpy as np
import pytest

from tftrl.config import BOT_POWER_NOISE_SIGMA, REWARD_TABLES
from tftrl.env import OBS_DIM, TFTEnv


def test_random_rollouts_terminate_and_masks_valid():
    env = TFTEnv(seed=0)
    for ep in range(20):
        obs, info = env.reset(seed=ep); done = False; steps = 0
        while not done:
            m = info["action_mask"]; assert m.any(); assert obs.shape == (OBS_DIM,)
            assert obs.dtype == np.float32 and np.isfinite(obs).all()
            a = int(np.random.default_rng(ep * 1000 + steps).choice(np.flatnonzero(m)))
            obs, r, done, _, info = env.step(a); steps += 1
            if not done:
                assert r == 0
        assert 1 <= info["placement"] <= 8 and steps < 200
        assert r == REWARD_TABLES["ranker"][info["placement"] - 1]
        assert len(info["episode_log"]) == steps


def test_reproducible_with_seed():
    def run(seed):
        env = TFTEnv(seed=seed); obs, info = env.reset(seed=seed); done = False; rs = []
        while not done:
            obs, r, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0])); rs.append(r)
        return info["placement"], len(rs), float(obs.sum())
    assert run(7) == run(7)


def test_reward_variants():
    for reward in ("symmetric", "ranker_centered"):
        env = TFTEnv(reward=reward, seed=1); _, info = env.reset(seed=1); done = False
        while not done:
            _, r, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[-1]))
        assert r == pytest.approx(REWARD_TABLES[reward][info["placement"] - 1])


def test_random_lobby_varies():
    env = TFTEnv(lobby="random", seed=3)
    assert env.bot_noise == BOT_POWER_NOISE_SIGMA
    comps = set()
    for i in range(20):
        env.reset()
        comps.add(tuple(env.bot_names))
        assert all(p.power_noise != 1.0 for p in env.lobby.players[1:])
        assert env.lobby.players[0].power_noise == 1.0
    assert len(comps) >= 2
    assert TFTEnv(lobby="default").bot_noise == 0.0


def test_invalid_action_raises():
    env = TFTEnv(seed=0); _, info = env.reset(seed=0)
    bad = int(np.flatnonzero(~info["action_mask"])[0]) if (~info["action_mask"]).any() else None
    if bad is not None:
        with pytest.raises(ValueError):
            env.step(bad)
    with pytest.raises(ValueError):
        env.step(96)


def test_obs_phase_onehot_and_augment_offers():
    env = TFTEnv(seed=4); obs, info = env.reset(seed=4)
    while True:
        if obs[1] == 1.0:  # AUGMENT phase
            assert obs[:4].sum() == 1.0
            break
        obs, _, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
        assert not done
