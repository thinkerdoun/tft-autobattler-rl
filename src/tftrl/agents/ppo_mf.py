"""행동 출력 분리 PPO (multi-discrete). 확장 B1: 96개 조합 단일 softmax 대신 phase별 독립 헤드로 행동을 뽑는다.

- ROUND: 레벨업 2 × 리롤 기준 4 × 라인 6 × 연패 2 의 4개 헤드 (각 헤드 마스크는 96 마스크에서 유도: 그 값을 갖는
  유효 조합이 하나라도 있으면 허용. ROUND 마스크는 곱 구조(레벨 9면 레벨업만 금지)라 헤드 마스크의 곱 = 원래 마스크)
- AUGMENT 3 / CRAFT 7 / CAROUSEL 3: phase마다 헤드 하나 (마스크 = 96 마스크의 앞 n칸)
- phase는 관측의 phase one-hot(OBS_SLICES["phase"])에서 읽는다.
- logp = 활성 헤드 logp 합, 엔트로피 = 활성 헤드 엔트로피 합(= 96 결합분포의 엔트로피).
환경에는 기존과 같은 96 공간 정수 행동을 넘긴다(ROUND는 actions.encode_round와 같은 인코딩).
롤아웃·GAE·클리핑·advantage 정규화·체크포인트 형식은 PPOAgent를 그대로 상속한다(분포 `_dist`만 교체).
"""
from dataclasses import asdict

import torch

from tftrl.actions import Phase
from tftrl.agents.networks import MASK_VALUE
from tftrl.agents.ppo import ActorCritic, PPOAgent, PPOConfig
from tftrl.env import OBS_SLICES

HEADS = [("level", 2), ("roll", 4), ("line", 6), ("loss", 2), ("augment", 3), ("craft", 7), ("carousel", 3)]
HEAD_SLICES: dict[str, slice] = {}
_o = 0
for _name, _n in HEADS:
    HEAD_SLICES[_name] = slice(_o, _o + _n)
    _o += _n
N_LOGITS = _o  # 27
N_ROUND_HEADS = 4
ROUND_SHAPE = (2, 4, 6, 2)  # a = level*48 + roll*12 + line*2 + loss
ROUND_STRIDES = (48, 12, 2, 1)
# ACTIVE[phase, k]: phase에서 헤드 k를 쓰는가
ACTIVE = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 1]],
                      dtype=torch.bool)
assert int(Phase.ROUND) == 0 and [int(p) for p in Phase] == [0, 1, 2, 3]


def split_action(a: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """96 공간 행동 (B,) → 헤드별 하위 행동 (B, 7). 비활성 헤드는 0."""
    rnd = phase == int(Phase.ROUND)
    subs = torch.zeros((len(a), len(HEADS)), dtype=torch.long, device=a.device)
    for k, (stride, n) in enumerate(zip(ROUND_STRIDES, ROUND_SHAPE)):
        subs[:, k] = torch.where(rnd, (a // stride) % n, 0)
    for k in range(N_ROUND_HEADS, len(HEADS)):
        subs[:, k] = torch.where(phase == k - N_ROUND_HEADS + 1, a, 0)
    return subs


def join_action(subs: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """헤드별 하위 행동 (B, 7) → 96 공간 행동 (B,)."""
    round_a = sum(subs[:, k] * s for k, s in enumerate(ROUND_STRIDES))
    other_a = subs[:, N_ROUND_HEADS:].gather(1, (phase - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
    return torch.where(phase == int(Phase.ROUND), round_a, other_a)


def _build_tables():
    """패딩 표: 헤드 k의 j번째 값 ↔ 로짓 열 (PAD_IDX, PAD_OK), 96 행동 ↔ 헤드 값 지시행렬 (MASK_MAP)."""
    width = max(n for _, n in HEADS)
    pad_idx = torch.zeros((len(HEADS), width), dtype=torch.long)
    pad_ok = torch.zeros((len(HEADS), width), dtype=torch.bool)
    mask_map = torch.zeros((96, N_LOGITS))
    for k, (name, n) in enumerate(HEADS):
        off = HEAD_SLICES[name].start
        pad_idx[k, :n] = torch.arange(off, off + n)
        pad_ok[k, :n] = True
        if k < N_ROUND_HEADS:
            for a in range(96):
                mask_map[a, off + (a // ROUND_STRIDES[k]) % ROUND_SHAPE[k]] = 1.0
        else:
            mask_map[torch.arange(n), torch.arange(off, off + n)] = 1.0
    return pad_idx, pad_ok, mask_map


PAD_IDX, PAD_OK, MASK_MAP = _build_tables()


def head_masks(mask: torch.Tensor) -> list[torch.Tensor]:
    """96 마스크 (B, 96) → 헤드별 마스크 리스트. ROUND 헤드: 그 값을 갖는 유효 조합이 있으면 허용,
    그 밖의 헤드: 96 마스크의 앞 n칸. 비활성 헤드의 마스크는 쓰이지 않는다."""
    hm = (mask.float() @ MASK_MAP.to(mask.device)) > 0  # (B, 27)
    return [hm[:, HEAD_SLICES[name]] for name, _ in HEADS]


class FactoredDist:
    """phase별 활성 헤드들의 독립 Categorical 곱. PPOAgent가 쓰는 sample/log_prob/entropy/probs를 제공한다.
    헤드 7개를 (B, 7, 7)로 패딩해 log-softmax 한 번으로 계산한다(패딩·무효 칸은 MASK_VALUE → 확률 0)."""

    def __init__(self, logits: torch.Tensor, mask: torch.Tensor, phase: torch.Tensor):
        dev = logits.device
        self.phase = phase
        self.active = ACTIVE.to(dev)[phase].float()  # (B, 7)
        idx = PAD_IDX.to(dev)
        hm = (mask.float() @ MASK_MAP.to(dev)) > 0  # (B, 27)
        ok = hm[:, idx] & PAD_OK.to(dev)  # (B, 7, 7)
        self.logits = logits[:, idx].masked_fill(~ok, MASK_VALUE)
        self.logp = torch.log_softmax(self.logits, -1)
        self.p = self.logp.exp()

    def sample(self) -> torch.Tensor:
        u = torch.rand_like(self.logits).clamp_(1e-20, 1.0)
        return join_action((self.logits - (-u.log()).log()).argmax(-1), self.phase)  # Gumbel-max

    def log_prob(self, a: torch.Tensor) -> torch.Tensor:
        subs = split_action(a, self.phase)
        lp = self.logp.gather(-1, subs.unsqueeze(-1)).squeeze(-1)  # (B, 7)
        return (lp * self.active).sum(1)

    def _head_entropy(self) -> torch.Tensor:
        return -(self.p * self.logp).sum(-1) * self.active  # (B, 7); 확률 0 칸은 0·(유한 음수) = 0

    def entropy(self) -> torch.Tensor:
        return self._head_entropy().sum(1)

    def head_entropy_means(self) -> dict[str, float]:
        """헤드별 엔트로피의, 그 헤드가 활성인 샘플 평균 (활성 샘플 없으면 제외)."""
        h, n = self._head_entropy().sum(0).tolist(), self.active.sum(0).tolist()
        return {f"ent_{name}": h[k] / n[k] for k, (name, _) in enumerate(HEADS) if n[k] > 0}

    def head_probs(self) -> dict[str, torch.Tensor]:
        return {name: self.p[:, k, :n] for k, (name, n) in enumerate(HEADS)}

    @property
    def probs(self) -> torch.Tensor:
        """96 공간 결합 확률 (B, 96). 결합 argmax = 헤드별 argmax 조합."""
        p = list(self.head_probs().values())
        B = len(self.phase)
        joint = (p[0][:, :, None, None, None] * p[1][:, None, :, None, None]
                 * p[2][:, None, None, :, None] * p[3][:, None, None, None, :]).reshape(B, -1)
        for k in range(N_ROUND_HEADS, len(HEADS)):
            other = torch.zeros_like(joint)
            other[:, :HEADS[k][1]] = p[k]
            joint = torch.where((self.phase == k - N_ROUND_HEADS + 1).unsqueeze(1), other, joint)
        return joint


class PPOMFAgent(PPOAgent):
    def __init__(self, obs_dim: int, n_actions: int, cfg: PPOConfig):
        self.obs_dim, self.n_actions, self.cfg = obs_dim, n_actions, cfg
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)
        self.net = ActorCritic(obs_dim, N_LOGITS, cfg.hidden).to(self.device)  # 정책 출력 27 = 헤드 로짓을 이어 붙인 것
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)

    def _dist(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[FactoredDist, torch.Tensor]:
        logits, value = self.net(obs)
        phase = obs[:, OBS_SLICES["phase"]].argmax(1)
        return FactoredDist(logits, mask, phase), value

    def _update(self, obs, mask, act, old_logp, adv, returns) -> dict:
        stats = super()._update(obs, mask, act, old_logp, adv, returns)
        with torch.no_grad():  # 헤드별 엔트로피: 업데이트 후 정책, 같은 롤아웃 배치
            stats.update(self._dist(obs, mask)[0].head_entropy_means())
        return stats

    def save(self, path) -> None:
        torch.save({"algo": "ppo_mf", "net": self.net.state_dict(), "cfg": asdict(self.cfg),
                    "obs_dim": self.obs_dim, "n_actions": self.n_actions}, path)
