"""PPO (clip) + GAE + 행동 마스크. 마스크를 롤아웃 버퍼에 저장해 업데이트 때 같은 마스크로 logp·엔트로피를 계산한다."""
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from tftrl.agents.common import EpisodeTracker
from tftrl.agents.networks import MLP, masked_logits


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    n_steps: int = 256              # env당 롤아웃 길이
    epochs: int = 4
    minibatch: int = 512
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    total_steps: int = 1_000_000    # 전이 수(모든 env 합)
    hidden: tuple[int, ...] = (256, 256)
    device: str = "cuda"
    seed: int = 0


class ActorCritic(nn.Module):
    """공유 트렁크(MLP 은닉층) + policy 헤드(로짓) + value 헤드."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: tuple[int, ...]):
        super().__init__()
        self.trunk = nn.Sequential(MLP(obs_dim, hidden[-1], hidden[:-1]), nn.ReLU())
        self.policy_head = nn.Linear(hidden[-1], n_actions)
        self.value_head = nn.Linear(hidden[-1], 1)
        # 직교 초기화: 정책 헤드는 작은 gain으로 초기 정책을 거의 균등하게
        for m in self.trunk.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, math.sqrt(2)); nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy_head.weight, 0.01); nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, 1.0); nn.init.zeros_(self.value_head.bias)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        return self.policy_head(h), self.value_head(h).squeeze(-1)


class PPOAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: PPOConfig):
        self.obs_dim, self.n_actions, self.cfg = obs_dim, n_actions, cfg
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)  # PPO의 난수는 모두 torch (샘플링·초기화·미니배치 순열)
        self.net = ActorCritic(obs_dim, n_actions, cfg.hidden).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)

    def _dist(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        logits, value = self.net(obs)
        return Categorical(logits=masked_logits(logits, mask)), value

    def act(self, obs, mask, greedy: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(np.asarray(mask, dtype=bool), device=self.device)
        with torch.no_grad():
            dist, value = self._dist(obs_t, mask_t)
            actions = dist.probs.argmax(1) if greedy else dist.sample()
            logp = dist.log_prob(actions)
        return actions.cpu().numpy(), logp.cpu().numpy(), value.cpu().numpy()

    def learn(self, vec_env, logger: Callable[[dict], None] | None = None) -> None:
        cfg, dev = self.cfg, self.device
        obs, masks = vec_env.reset()
        n_envs, T = len(obs), cfg.n_steps
        buf_obs = torch.zeros((T, n_envs, self.obs_dim), device=dev)
        buf_mask = torch.zeros((T, n_envs, self.n_actions), dtype=torch.bool, device=dev)
        buf_act = torch.zeros((T, n_envs), dtype=torch.long, device=dev)
        buf_logp, buf_val, buf_rew, buf_done = (torch.zeros((T, n_envs), device=dev) for _ in range(4))
        tracker = EpisodeTracker(n_envs)
        step, t0 = 0, time.time()
        n_iters = math.ceil(cfg.total_steps / (T * n_envs))

        for _ in range(n_iters):
            # --- 롤아웃 수집 ---
            for t in range(T):
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=dev)
                mask_t = torch.as_tensor(masks, dtype=torch.bool, device=dev)
                with torch.no_grad():
                    dist, value = self._dist(obs_t, mask_t)
                    actions = dist.sample()
                buf_obs[t], buf_mask[t], buf_act[t] = obs_t, mask_t, actions
                buf_logp[t], buf_val[t] = dist.log_prob(actions), value
                obs, masks, rewards, dones, infos = vec_env.step(actions.cpu().numpy())
                buf_rew[t] = torch.as_tensor(rewards, dtype=torch.float32, device=dev)
                buf_done[t] = torch.as_tensor(dones, dtype=torch.float32, device=dev)
                tracker.update(rewards, dones, infos)
            step += T * n_envs

            # --- GAE: done[t]이면 t 다음 상태는 새 판(자동 reset)이므로 부트스트랩하지 않는다 ---
            with torch.no_grad():
                next_value = self.net(torch.as_tensor(obs, dtype=torch.float32, device=dev))[1]
                adv = torch.zeros_like(buf_rew)
                gae = torch.zeros(n_envs, device=dev)
                for t in reversed(range(T)):
                    nonterminal = 1.0 - buf_done[t]
                    delta = buf_rew[t] + cfg.gamma * next_value * nonterminal - buf_val[t]
                    gae = delta + cfg.gamma * cfg.gae_lambda * nonterminal * gae
                    adv[t] = gae
                    next_value = buf_val[t]
                returns = adv + buf_val

            stats = self._update(buf_obs.flatten(0, 1), buf_mask.flatten(0, 1), buf_act.flatten(),
                                 buf_logp.flatten(), adv.flatten(), returns.flatten())
            if logger is not None:
                logger({"step": step, **tracker.summary(), **stats, "wall_time": time.time() - t0})

    def _update(self, obs, mask, act, old_logp, adv, returns) -> dict:
        cfg = self.cfg
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # 배치 전체 기준 advantage 정규화
        B = len(obs)
        mb = min(cfg.minibatch, B)
        sums = {"loss": 0.0, "pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        n = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(B, device=obs.device)
            for start in range(0, B, mb):
                i = perm[start:start + mb]
                dist, value = self._dist(obs[i], mask[i])  # 수집 때와 같은 마스크
                logp = dist.log_prob(act[i])
                entropy = dist.entropy().mean()
                log_ratio = logp - old_logp[i]
                ratio = log_ratio.exp()
                pg_loss = -torch.min(ratio * adv[i], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[i]).mean()
                v_loss = 0.5 * (value - returns[i]).pow(2).mean()
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_frac = ((ratio - 1).abs() > cfg.clip).float().mean()
                for k, v in zip(sums, (loss, pg_loss, v_loss, entropy, approx_kl, clip_frac)):
                    sums[k] += v.item()
                n += 1
        return {k: v / n for k, v in sums.items()}

    def save(self, path) -> None:
        torch.save({"net": self.net.state_dict(), "cfg": asdict(self.cfg),
                    "obs_dim": self.obs_dim, "n_actions": self.n_actions}, path)

    def load(self, path) -> None:
        self.net.load_state_dict(torch.load(path, map_location=self.device)["net"])
