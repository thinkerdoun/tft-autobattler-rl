import numpy as np
import torch

from test_dqn import DEVICE, N_ACTIONS, VALID, BanditVecEnv
from tftrl.agents.networks import masked_logits
from tftrl.agents.ppo import PPOAgent, PPOConfig


def test_ppo_learns_bandit():
    agent = PPOAgent(4, N_ACTIONS, PPOConfig(total_steps=20_000, device=DEVICE, seed=0))
    logs = []
    agent.learn(BanditVecEnv(n_envs=4), logs.append)
    assert logs and logs[-1]["step"] >= 20_000 and "entropy" in logs[-1]
    actions, logp, value = agent.act(np.zeros((8, 4), np.float32), np.tile(VALID, (8, 1)), greedy=True)
    assert (actions == 2).all()
    assert logp.shape == (8,) and value.shape == (8,)


def test_ppo_mask_zero_prob():
    agent = PPOAgent(4, N_ACTIONS, PPOConfig(total_steps=1_000, device=DEVICE, seed=1))
    with torch.no_grad():  # 정책이 무효 행동 1, 4를 강하게 선호하도록 만들어도 확률 0이어야 한다
        agent.net.policy_head.bias[[1, 4]] = 50.0
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(1_000, 4)).astype(np.float32)
    masks = np.tile(VALID, (1_000, 1))
    with torch.no_grad():
        logits, _ = agent.net(torch.as_tensor(obs, device=DEVICE))
        probs = torch.softmax(masked_logits(logits, torch.as_tensor(masks, device=DEVICE)), -1).cpu().numpy()
    assert probs[:, ~VALID].max() < 1e-6
    np.testing.assert_allclose(probs.sum(1), 1.0, rtol=1e-5)
    actions, logp, _ = agent.act(obs, masks)
    assert VALID[actions].all()
    np.testing.assert_allclose(np.exp(logp), probs[np.arange(1_000), actions], rtol=1e-4)


def test_ppo_save_load_roundtrip(tmp_path):
    a = PPOAgent(4, N_ACTIONS, PPOConfig(total_steps=1_000, device=DEVICE, seed=2))
    b = PPOAgent(4, N_ACTIONS, PPOConfig(total_steps=1_000, device=DEVICE, seed=3))
    a.save(tmp_path / "ppo.pt")
    b.load(tmp_path / "ppo.pt")
    obs = np.random.default_rng(0).normal(size=(16, 4)).astype(np.float32)
    m = np.ones((16, N_ACTIONS), bool)
    (aa, al, av), (ba, bl, bv) = a.act(obs, m, greedy=True), b.act(obs, m, greedy=True)
    assert (aa == ba).all()
    np.testing.assert_allclose(al, bl, rtol=1e-5)
    np.testing.assert_allclose(av, bv, rtol=1e-5)
