"""단일 에이전트 Gym 스타일 환경. 에이전트 = 0번 플레이어, 나머지 7명은 규칙 봇."""
import math
from dataclasses import replace

import numpy as np

from tftrl import config
from tftrl.actions import ACTION_DIM, Phase, action_mask
from tftrl.augments import AUGMENTS, tier_mult
from tftrl.board import board_power, board_units
from tftrl.bots import LOBBIES, make_bots, sample_random_lobby
from tftrl.items import Component, Item
from tftrl.lobby import Lobby
from tftrl.player import LINE_TARGETS, N_LINES, PlayerState, line_progress
from tftrl.units import UNITS, Role, star_of

N_AUG = len(AUGMENTS)
_FRONT_ROLES = frozenset({Role.PURE_TANK, Role.CC_TANK, Role.AD_BRUISER, Role.AP_BRUISER})

# 관측 벡터 구성 (spec §7.2) — (이름, 길이)
OBS_LAYOUT = [
    ("phase", 4), ("stage", 1), ("round", 1), ("hp", 1), ("gold", 1), ("level", 1), ("xp", 1), ("streak", 1),
    ("line", N_LINES), ("line_progress", N_LINES), ("board_power", 1), ("carry_stars", 2), ("front_stars", 1),
    ("components", 3), ("items", 6), ("augments_held", N_AUG), ("augments_offered", 3 * N_AUG),
    ("offer_tier", 3), ("free_rerolls", 1), ("losses_left", 1), ("others_hp", 7), ("alive", 1),
    ("line_contention", N_LINES),
]
OBS_SLICES: dict[str, slice] = {}
_off = 0
for _name, _n in OBS_LAYOUT:
    OBS_SLICES[_name] = slice(_off, _off + _n)
    _off += _n
OBS_DIM = _off


def encode_obs(p: PlayerState, lobby: Lobby, phase: Phase, ctx: dict) -> np.ndarray:
    o = np.zeros(OBS_DIM, dtype=np.float32)
    S = OBS_SLICES
    stage = lobby.stage
    o[S["phase"].start + int(phase)] = 1.0
    o[S["stage"]] = stage / 7
    o[S["round"]] = lobby.round / 7
    o[S["hp"]] = max(p.hp, 0) / 100
    o[S["gold"]] = p.gold / 100
    o[S["level"]] = p.level / 9
    o[S["xp"]] = p.xp / 80
    o[S["streak"]] = p.streak / 10
    o[S["line"].start + p.line] = 1.0
    o[S["line_progress"]] = [line_progress(p, line) for line in range(N_LINES)]
    o[S["board_power"]] = board_power(p) / 50
    o[S["carry_stars"]] = [star_of(int(p.copies[u]), UNITS[u].cost) / 3 for u in LINE_TARGETS[p.line][:2]]
    o[S["front_stars"]] = sum(s for u, s in board_units(p) if u.role in _FRONT_ROLES) / 10
    o[S["components"]] = [p.components.count(c) / 5 for c in Component]
    o[S["items"]] = [p.items.count(i) / 3 for i in Item]
    for aug, tier in p.augments:
        o[S["augments_held"].start + aug.id] = tier_mult(tier)
    if phase == Phase.AUGMENT:
        for j, aug in enumerate(ctx.get("offers", [])):
            o[S["augments_offered"].start + j * N_AUG + aug.id] = 1.0
        o[S["offer_tier"].start + ctx["tier"]] = 1.0
    o[S["free_rerolls"]] = p.free_rerolls / 20
    o[S["losses_left"]] = max(p.hp, 0) / (config.STAGE_DAMAGE[stage] + 5) / 10
    others = [q for q in lobby.players if q.pid != p.pid]
    o[S["others_hp"]] = sorted((max(q.hp, 0) / 100 if q.alive else 0.0 for q in others), reverse=True)
    o[S["alive"]] = sum(q.alive for q in lobby.players) / 8
    for q in others:
        if q.alive:
            o[S["line_contention"].start + q.line] += 1 / 7
    return o


class TFTEnv:
    """reset() → (obs, info), step(a) → (obs, reward, terminated, truncated=False, info).
    info["action_mask"](bool[96])는 항상 포함, 종료 시 info["placement"], info["episode_log"],
    info["early_power_pct"] (2-1 시점 로비 내 보드파워 백분위, 미도달이면 NaN)."""

    def __init__(self, reward: str = "ranker", lobby: str = "default", seed: int | None = None,
                 win_k: float = config.WIN_K, bot_noise: float | None = None):
        if reward not in config.REWARD_TABLES:
            raise ValueError(f"unknown reward {reward!r}")
        if lobby not in LOBBIES:
            raise ValueError(f"unknown lobby {lobby!r}")
        self.reward_name = reward
        self.reward_table = config.REWARD_TABLES[reward]
        self.lobby_name = lobby
        self.win_k = win_k
        if bot_noise is None:
            bot_noise = config.BOT_POWER_NOISE_SIGMA if lobby == "random" else 0.0
        self.bot_noise = bot_noise
        self.rng = np.random.default_rng(seed)
        self.lobby: Lobby | None = None
        self.bot_names: list[str] | None = None
        self._decision: tuple[Phase, dict] | None = None
        self._early_power_pct: float | None = None

    @property
    def agent(self) -> PlayerState:
        return self.lobby.players[0]

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        names = LOBBIES[self.lobby_name]
        if names is None:
            names = sample_random_lobby(self.rng)
        self.bot_names = list(names)
        self.lobby = Lobby([None] + make_bots(self.bot_names), self.rng, win_k=self.win_k, bot_noise=self.bot_noise)
        self._early_power_pct = None
        self._decision = self.lobby.next_decision()
        self._note_early_power()
        phase, ctx = self._decision
        return encode_obs(self.agent, self.lobby, phase, ctx), {"action_mask": self.lobby.current_mask.copy()}

    def step(self, a: int):
        if self._decision is None:
            raise RuntimeError("episode is over; call reset()")
        a = int(a)
        if not (0 <= a < ACTION_DIM) or not self.lobby.current_mask[a]:
            raise ValueError(f"action {a} is masked out in phase {self._decision[0].name}")
        self.lobby.apply_agent_action(a)
        self._decision = self.lobby.next_decision()
        self._note_early_power()
        if self._decision is None:
            placement = self.lobby.placements()[0]
            info = {"action_mask": action_mask(Phase.ROUND, self.agent, {}), "placement": placement,
                    "episode_log": list(self.lobby.log),
                    "early_power_pct": math.nan if self._early_power_pct is None else self._early_power_pct}
            obs = encode_obs(self.agent, self.lobby, Phase.ROUND, {})
            return obs, float(self.reward_table[placement - 1]), True, False, info
        phase, ctx = self._decision
        obs = encode_obs(self.agent, self.lobby, phase, ctx)
        return obs, 0.0, False, False, {"action_mask": self.lobby.current_mask.copy()}

    def _note_early_power(self) -> None:
        """2-1 첫 결정 시점에 생존한 다른 플레이어 대비 에이전트 보드파워 백분위(0–100, 동률은 절반)를 기록.
        연패 운영의 파워 감소는 빼고 잰다(초반 파워가 연패 선택의 원인인지 보려는 지표)."""
        if self._early_power_pct is not None or self._decision is None:
            return
        if (self.lobby.stage, self.lobby.round) < (2, 1):
            return
        mine = board_power(replace(self.agent, loss_mode=False))
        others = [board_power(replace(q, loss_mode=False)) for q in self.lobby.players[1:] if q.alive]
        below = sum(x < mine for x in others) + 0.5 * sum(x == mine for x in others)
        self._early_power_pct = 100.0 * below / len(others) if others else math.nan
