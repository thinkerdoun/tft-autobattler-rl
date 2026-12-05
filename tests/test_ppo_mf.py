import numpy as np
import pytest
import torch

from test_dqn import DEVICE, BanditVecEnv
from tftrl.actions import ACTION_DIM, Phase, RoundAction, encode_round
from tftrl.agents.ppo import PPOConfig
from tftrl.agents.ppo_mf import HEAD_SLICES, HEADS, PPOMFAgent, join_action, split_action
from tftrl.env import OBS_SLICES

ROUND_MASK = np.ones(ACTION_DIM, bool)
ROUND_MASK_L9 = ROUND_MASK.copy()
ROUND_MASK_L9[48:] = False  # 레벨 9: 레벨업 금지
CRAFT_MASK = np.zeros(ACTION_DIM, bool)
CRAFT_MASK[[0, 2, 6]] = True
TARGET_ROUND = encode_round(RoundAction(False, 2, 3, True))  # 31
TARGET_CRAFT = 2


def phase_obs(phases, obs_dim=4):
    o = np.zeros((len(phases), obs_dim), np.float32)
    o[np.arange(len(phases)), OBS_SLICES["phase"].start + np.asarray(phases)] = 1.0
    return o


class PhaseBanditVecEnv(BanditVecEnv):
    """test_dqn 토이 bandit의 96 행동 버전: 짝수 env는 ROUND(레벨업 금지), 홀수 env는 CRAFT 결정.
    ROUND는 행동 31(=레벨업X·리롤2·라인3·연패O)만, CRAFT는 행동 2만 보상 +1. 한 스텝 후 종료."""

    def _obs_masks(self):
        phases = [Phase.ROUND if i % 2 == 0 else Phase.CRAFT for i in range(self.n)]
        masks = np.stack([ROUND_MASK_L9 if p == Phase.ROUND else CRAFT_MASK for p in phases])
        return phase_obs([int(p) for p in phases], self.obs_dim), masks

    def step(self, actions):
        actions = np.asarray(actions)
        _, masks = self._obs_masks()
        assert masks[np.arange(self.n), actions].all(), "마스크 밖 행동이 env에 들어옴"
        target = np.where(np.arange(self.n) % 2 == 0, TARGET_ROUND, TARGET_CRAFT)
        rewards = (actions == target).astype(np.float32)
        infos = [{"placement": 1 if r else 8} for r in rewards]
        obs, masks = self._obs_masks()
        return obs, masks, rewards, np.ones(self.n, bool), infos


def test_obs_phase_slice_is_one_hot_prefix():
    assert OBS_SLICES["phase"] == slice(0, 4)
    assert [n for n, _ in HEADS] == ["level", "roll", "line", "loss", "augment", "craft", "carousel"]


@pytest.mark.parametrize("phase,valid", [
    (Phase.ROUND, range(96)), (Phase.AUGMENT, range(3)), (Phase.CRAFT, range(7)), (Phase.CAROUSEL, range(3))])
def test_split_join_roundtrip(phase, valid):
    a = torch.tensor(list(valid))
    ph = torch.full_like(a, int(phase))
    subs = split_action(a, ph)
    assert subs.shape == (len(a), len(HEADS))
    assert (join_action(subs, ph) == a).all()
    if phase == Phase.ROUND:
        for x in range(96):  # 하위 행동 = actions.decode_round
            assert subs[x, :4].tolist() == [x // 48, (x % 48) // 12, (x % 12) // 2, x % 2]


def _agent(seed=0, steps=1_000):
    return PPOMFAgent(4, ACTION_DIM, PPOConfig(total_steps=steps, device=DEVICE, seed=seed))


def test_masked_combinations_have_zero_prob_and_logp_matches():
    agent = _agent(1)
    with torch.no_grad():  # 레벨업·CRAFT 무효 행동을 강하게 선호해도 확률 0
        agent.net.policy_head.bias.zero_()
        agent.net.policy_head.bias[HEAD_SLICES["level"].start + 1] = 50.0  # '레벨업'
        agent.net.policy_head.bias[HEAD_SLICES["craft"].start + 3:HEAD_SLICES["craft"].start + 6] = 50.0  # 무효 3..5
    phases = [0, 0, 2, 2] * 64
    obs = phase_obs(phases) + np.random.default_rng(0).normal(scale=0.1, size=(len(phases), 4)).astype(np.float32)
    masks = np.stack([ROUND_MASK_L9 if p == 0 else CRAFT_MASK for p in phases])
    obs_t, mask_t = torch.as_tensor(obs, device=DEVICE), torch.as_tensor(masks, device=DEVICE)
    with torch.no_grad():
        dist, _ = agent._dist(obs_t, mask_t)
        probs = dist.probs.cpu().numpy()
    assert probs.shape == (len(phases), ACTION_DIM)
    assert probs[~masks].max() < 1e-6
    np.testing.assert_allclose(probs.sum(1), 1.0, rtol=1e-5)
    actions, logp, value = agent.act(obs, masks)
    assert masks[np.arange(len(phases)), actions].all()
    np.testing.assert_allclose(np.exp(logp), probs[np.arange(len(phases)), actions], rtol=1e-4)
    assert logp.shape == value.shape == (len(phases),)
    # 엔트로피 = 활성 헤드 엔트로피 합 = 96 결합분포 엔트로피
    with torch.no_grad():
        joint_h = -(dist.probs * dist.probs.clamp_min(1e-30).log()).sum(1)
        np.testing.assert_allclose(dist.entropy().cpu().numpy(), joint_h.cpu().numpy(), rtol=1e-4, atol=1e-5)


def test_round_level9_mask_blocks_level_head_only():
    agent = _agent(2)
    obs, masks = phase_obs([0] * 8), np.tile(ROUND_MASK_L9, (8, 1))
    with torch.no_grad():
        dist, _ = agent._dist(torch.as_tensor(obs, device=DEVICE), torch.as_tensor(masks, device=DEVICE))
        hp = dist.head_probs()
    assert hp["level"][:, 1].max() < 1e-6
    for name in ("roll", "line", "loss"):  # 나머지 헤드는 모두 열림 (초기 정책 ≈ 균등)
        assert hp[name].min() > 0.05


def test_ppo_mf_learns_phase_bandit():
    agent = _agent(0, steps=20_000)
    logs = []
    agent.learn(PhaseBanditVecEnv(n_envs=4), logs.append)
    assert logs and logs[-1]["step"] >= 20_000
    for k in ("entropy", "ent_level", "ent_roll", "ent_line", "ent_loss", "ent_craft"):
        assert k in logs[-1]
    obs, masks = PhaseBanditVecEnv(n_envs=8)._obs_masks()
    actions, _, _ = agent.act(obs, masks, greedy=True)
    assert actions.tolist() == [TARGET_ROUND, TARGET_CRAFT] * 4


def test_ppo_mf_save_load_roundtrip(tmp_path):
    a, b = _agent(3), _agent(4)
    a.save(tmp_path / "m.pt")
    assert torch.load(tmp_path / "m.pt", map_location="cpu")["algo"] == "ppo_mf"
    b.load(tmp_path / "m.pt")
    obs = phase_obs([0, 1, 2, 3] * 4) + np.random.default_rng(0).normal(size=(16, 4)).astype(np.float32) * 0.1
    m = np.tile(ROUND_MASK, (16, 1))
    (aa, al, av), (ba, bl, bv) = a.act(obs, m, greedy=True), b.act(obs, m, greedy=True)
    assert (aa == ba).all()
    np.testing.assert_allclose(al, bl, rtol=1e-5)
    np.testing.assert_allclose(av, bv, rtol=1e-5)


def test_real_env_masks_factorize_and_actions_valid():
    from tftrl.agents.ppo_mf import head_masks
    from tftrl.env import OBS_DIM, TFTEnv
    agent = PPOMFAgent(OBS_DIM, ACTION_DIM, PPOConfig(device=DEVICE, seed=5))
    env = TFTEnv()
    obs, info = env.reset(seed=7)
    seen, done = set(), False
    while not done:
        mask = info["action_mask"]
        phase = int(np.argmax(obs[OBS_SLICES["phase"]]))
        seen.add(phase)
        if phase == Phase.ROUND:  # ROUND 마스크 = 헤드 마스크의 곱
            hm = [h[0].numpy() for h in head_masks(torch.as_tensor(mask[None]))[:4]]
            prod = hm[0][:, None, None, None] & hm[1][None, :, None, None] & hm[2][None, None, :, None] & hm[3]
            assert (prod.reshape(-1) == mask).all()
        a, _, _ = agent.act(obs[None], mask[None])
        assert mask[a[0]]
        obs, _, done, _, info = env.step(int(a[0]))
    assert seen == {0, 1, 2, 3}


# ------------------------------------------------------------------ 로더: 기존 체크포인트는 그대로, ppo_mf 인식
ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
OLD_MODELS = [ROOT / "models" / "main_ppo_ranker_seed1.pt", ROOT / "models" / "main_dqn_ranker_seed1.pt"]


def _loaders():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate
    from tftrl import replay
    return evaluate, replay


def _probe_obs_masks(n=64):
    from tftrl.env import TFTEnv
    env, obs, masks = TFTEnv(), [], []
    o, info = env.reset(seed=11)
    while len(obs) < n:
        obs.append(o)
        masks.append(info["action_mask"])
        o, _, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
        if done:
            o, info = env.reset(seed=12)
    return np.stack(obs), np.stack(masks)


@pytest.mark.parametrize("path", OLD_MODELS, ids=lambda p: p.stem)
def test_existing_checkpoints_load_unchanged(path):
    from tftrl.agents.dqn import DQNAgent, DQNConfig
    from tftrl.agents.ppo import PPOAgent, PPOConfig
    evaluate, replay = _loaders()
    ckpt = torch.load(path, map_location="cpu")
    assert "algo" not in ckpt
    cfg = dict(ckpt["cfg"], device="cpu", hidden=tuple(ckpt["cfg"]["hidden"]))
    ref = (PPOAgent(ckpt["obs_dim"], ckpt["n_actions"], PPOConfig(**cfg)) if "net" in ckpt
           else DQNAgent(ckpt["obs_dim"], ckpt["n_actions"], DQNConfig(**cfg)))
    ref.load(path)  # 변경 전 로더 동작을 직접 재현한 기준
    agent = evaluate.load_agent(path, "cpu")
    assert type(agent) is type(ref)
    obs, masks = _probe_obs_masks()
    want = evaluate.agent_policy(ref)(None, obs, masks)
    assert (np.asarray(evaluate.agent_policy(agent)(None, obs, masks)) == want).all()
    assert (np.asarray(evaluate.make_policy(str(path), "cpu")(None, obs, masks)) == want).all()
    assert (np.asarray(replay.make_policy(str(path), "cpu")(None, obs, masks)) == want).all()


def test_ppo_mf_checkpoint_via_loaders(tmp_path):
    from tftrl.env import OBS_DIM
    evaluate, replay = _loaders()
    a = PPOMFAgent(OBS_DIM, ACTION_DIM, PPOConfig(device="cpu", seed=8))
    a.save(tmp_path / "model.pt")
    agent = evaluate.load_agent(tmp_path / "model.pt", "cpu")
    assert type(agent) is PPOMFAgent
    obs, masks = _probe_obs_masks()
    want = evaluate.agent_policy(a)(None, obs, masks)
    assert (np.asarray(evaluate.make_policy(str(tmp_path / "model.pt"), "cpu")(None, obs, masks)) == want).all()
    assert (np.asarray(replay.make_policy(str(tmp_path / "model.pt"), "cpu")(None, obs, masks)) == want).all()


def test_train_script_ppo_mf_smoke(tmp_path):
    import csv
    import json
    import subprocess
    import sys
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--algo", "ppo_mf", "--total-steps", "2048",
                        "--n-envs", "2", "--eval-games", "4", "--out", str(tmp_path)],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    cfg = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert cfg["args"]["algo"] == "ppo_mf" and cfg["algo_config"]["ent_coef"] == 0.01
    with open(tmp_path / "train_log.csv", encoding="utf-8", newline="") as f:
        log = list(csv.DictReader(f))
    assert log and log[-1]["ent_line"] != "" and log[-1]["eps_or_entropy"] != ""
    assert torch.load(tmp_path / "model.pt", map_location="cpu")["algo"] == "ppo_mf"
