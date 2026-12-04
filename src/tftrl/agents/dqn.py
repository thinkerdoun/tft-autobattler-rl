"""Double DQN + 행동 마스크 (탐험·greedy·타깃 argmax 모두 유효 행동 안에서)."""
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from tftrl.agents.common import EpisodeTracker
from tftrl.agents.networks import MLP, masked_logits


@dataclass
class DQNConfig:
    lr: float = 1e-4
    gamma: float = 0.995
    buffer_size: int = 200_000
    batch_size: int = 256
    learning_starts: int = 10_000   # 전이 수(모든 env 합)
    train_every: int = 4            # 전이 train_every개마다 그래디언트 업데이트 1회
    target_update: int = 2_000      # 그래디언트 업데이트 단위로 타깃 네트워크 복사 주기
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.3     # total_steps의 이 비율 동안 선형 감소
    total_steps: int = 1_000_000    # 전이 수(모든 env 합)
    hidden: tuple[int, ...] = (256, 256)
    max_grad_norm: float = 10.0
    log_interval: int = 10_000      # 전이 수 기준 logger 호출 주기
    device: str = "cuda"
    seed: int = 0


class ReplayBuffer:
    """원형 버퍼. next_mask를 같이 저장해 Double DQN 타깃의 argmax를 마스크한다."""

    def __init__(self, size: int, obs_dim: int, n_actions: int):
        self.size, self.ptr, self.full = size, 0, False
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.next_mask = np.zeros((size, n_actions), bool)
        self.actions = np.zeros(size, np.int64)
        self.rewards = np.zeros(size, np.float32)
        self.dones = np.zeros(size, np.float32)

    def __len__(self) -> int:
        return self.size if self.full else self.ptr

    def add(self, obs, actions, rewards, next_obs, next_mask, dones) -> None:
        idx = (self.ptr + np.arange(len(obs))) % self.size
        self.obs[idx], self.actions[idx], self.rewards[idx] = obs, actions, rewards
        self.next_obs[idx], self.next_mask[idx], self.dones[idx] = next_obs, next_mask, dones
        self.full = self.full or self.ptr + len(obs) >= self.size
        self.ptr = int(idx[-1] + 1) % self.size

    def sample(self, batch_size: int, rng: np.random.Generator, device) -> tuple[torch.Tensor, ...]:
        i = rng.integers(0, len(self), batch_size)
        return tuple(torch.as_tensor(x[i], device=device) for x in
                     (self.obs, self.actions, self.rewards, self.next_obs, self.next_mask, self.dones))


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: DQNConfig):
        self.obs_dim, self.n_actions, self.cfg = obs_dim, n_actions, cfg
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.online = MLP(obs_dim, n_actions, cfg.hidden).to(self.device)
        self.target = MLP(obs_dim, n_actions, cfg.hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.buffer: ReplayBuffer | None = None  # learn()에서 생성 (평가만 할 때 메모리 절약)
        self.eps = cfg.eps_start
        self.n_updates = 0

    def epsilon_at(self, step: int) -> float:
        decay = max(1.0, self.cfg.eps_decay_frac * self.cfg.total_steps)
        frac = max(0.0, 1.0 - step / decay)
        return self.cfg.eps_end + (self.cfg.eps_start - self.cfg.eps_end) * frac

    def act(self, obs, mask, greedy: bool = False) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        with torch.no_grad():
            q = self.online(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
            actions = masked_logits(q, torch.as_tensor(mask, device=self.device)).argmax(1).cpu().numpy()
        if not greedy:
            explore = self.rng.random(len(actions)) < self.eps
            if explore.any():
                # 유효 행동에만 [0,1) 난수, 무효는 -1 → argmax = 유효 행동 중 균등 무작위
                scores = self.rng.random((int(explore.sum()), self.n_actions))
                scores[~mask[explore]] = -1.0
                actions[explore] = scores.argmax(1)
        return actions

    def update(self) -> dict:
        cfg = self.cfg
        obs, actions, rewards, next_obs, next_mask, dones = self.buffer.sample(cfg.batch_size, self.rng, self.device)
        q = self.online(obs).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            # Double DQN: 행동 선택은 온라인(마스크된 argmax), 평가는 타깃 네트워크
            a_star = masked_logits(self.online(next_obs), next_mask).argmax(1, keepdim=True)
            q_next = self.target(next_obs).gather(1, a_star).squeeze(1)
            y = rewards + cfg.gamma * (1.0 - dones) * q_next
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), cfg.max_grad_norm)
        self.opt.step()
        self.n_updates += 1
        if self.n_updates % cfg.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())
        return {"loss": loss.item(), "q_mean": q.mean().item()}

    def learn(self, vec_env, logger: Callable[[dict], None] | None = None) -> None:
        cfg = self.cfg
        obs, masks = vec_env.reset()
        n_envs = len(obs)
        if self.buffer is None:
            self.buffer = ReplayBuffer(cfg.buffer_size, self.obs_dim, self.n_actions)
        tracker = EpisodeTracker(n_envs)
        step, next_log, update_debt, losses = 0, cfg.log_interval, 0.0, []
        t0 = time.time()

        def log() -> None:
            if logger is not None:
                logger({"step": step, **tracker.summary(),
                        "loss": float(np.mean(losses)) if losses else math.nan,
                        "eps": self.eps, "updates": self.n_updates, "wall_time": time.time() - t0})
            losses.clear()

        while step < cfg.total_steps:
            self.eps = self.epsilon_at(step)
            actions = self.act(obs, masks)
            next_obs, next_masks, rewards, dones, infos = vec_env.step(actions)
            # done이면 next_obs는 자동 reset된 새 판의 관측이지만 (1-d)로 타깃에서 빠진다
            self.buffer.add(obs, actions, rewards, next_obs, next_masks, dones)
            tracker.update(rewards, dones, infos)
            obs, masks = next_obs, next_masks
            step += n_envs
            if step >= cfg.learning_starts and len(self.buffer) >= cfg.batch_size:
                update_debt += n_envs / cfg.train_every
                while update_debt >= 1.0:
                    losses.append(self.update()["loss"])
                    update_debt -= 1.0
            if step >= next_log or step >= cfg.total_steps:  # 주기 로그 + 마지막 로그 1회
                log()
                next_log += cfg.log_interval

    def save(self, path) -> None:
        torch.save({"online": self.online.state_dict(), "target": self.target.state_dict(),
                    "cfg": asdict(self.cfg), "obs_dim": self.obs_dim, "n_actions": self.n_actions}, path)

    def load(self, path) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.online.load_state_dict(ckpt["online"])
        self.target.load_state_dict(ckpt["target"])
