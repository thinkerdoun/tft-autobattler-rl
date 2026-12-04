import numpy as np
import torch

from tftrl.agents.dqn import DQNAgent, DQNConfig
from tftrl.agents.networks import MLP, masked_logits

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_ACTIONS = 5
VALID = np.array([True, False, True, True, False])  # 유효 행동 0, 2, 3


class BanditVecEnv:
    """Task 7 VecEnv와 같은 인터페이스의 토이 env: 상태 고정(obs=0), 한 스텝 후 종료.
    행동 2만 보상 +1, 나머지 유효 행동은 0. 끝난 env는 자동 reset."""

    def __init__(self, n_envs=4, obs_dim=4):
        self.n, self.obs_dim = n_envs, obs_dim

    def _obs_masks(self):
        return np.zeros((self.n, self.obs_dim), np.float32), np.tile(VALID, (self.n, 1))

    def reset(self):
        return self._obs_masks()

    def step(self, actions):
        actions = np.asarray(actions)
        assert VALID[actions].all(), "마스크 밖 행동이 env에 들어옴"
        rewards = (actions == 2).astype(np.float32)
        dones = np.ones(self.n, dtype=bool)
        infos = [{"placement": 1 if a == 2 else 8} for a in actions]
        obs, masks = self._obs_masks()
        return obs, masks, rewards, dones, infos

    def close(self):
        pass


def test_masked_logits_and_mlp_shapes():
    net = MLP(7, 3)
    assert net(torch.zeros(5, 7)).shape == (5, 3)
    x = torch.zeros(2, 3)
    mask = torch.tensor([[True, False, True], [False, False, True]])
    out = masked_logits(x, mask)
    assert out[0, 1] == -1e9 and out[1, 0] == -1e9 and out[1, 2] == 0


def test_dqn_learns_bandit():
    cfg = DQNConfig(lr=1e-3, gamma=0.99, buffer_size=5_000, batch_size=64, learning_starts=500, train_every=1,
                    target_update=200, eps_decay_frac=0.5, total_steps=5_000, device=DEVICE, seed=0)
    agent = DQNAgent(4, N_ACTIONS, cfg)
    logs = []
    agent.learn(BanditVecEnv(), logs.append)
    assert logs and "loss" in logs[-1] and logs[-1]["step"] >= 5_000
    acts = agent.act(np.zeros((8, 4), np.float32), np.tile(VALID, (8, 1)), greedy=True)
    assert (acts == 2).all()


def test_dqn_respects_mask():
    agent = DQNAgent(4, N_ACTIONS, DQNConfig(total_steps=1_000, device=DEVICE, seed=1))
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(1_000, 4)).astype(np.float32)
    masks = rng.random((1_000, N_ACTIONS)) < 0.4
    masks[np.arange(1_000), rng.integers(0, N_ACTIONS, 1_000)] = True  # 행마다 유효 ≥1
    for greedy in (True, False):
        agent.eps = 1.0
        acts = agent.act(obs, masks, greedy=greedy)
        assert masks[np.arange(1_000), acts].all()


def test_dqn_save_load_roundtrip(tmp_path):
    a = DQNAgent(4, N_ACTIONS, DQNConfig(total_steps=1_000, device=DEVICE, seed=2))
    b = DQNAgent(4, N_ACTIONS, DQNConfig(total_steps=1_000, device=DEVICE, seed=3))
    a.save(tmp_path / "dqn.pt")
    b.load(tmp_path / "dqn.pt")
    obs = np.random.default_rng(0).normal(size=(16, 4)).astype(np.float32)
    m = np.ones((16, N_ACTIONS), bool)
    assert (a.act(obs, m, greedy=True) == b.act(obs, m, greedy=True)).all()
