"""전투 판정: Bradley–Terry 승리 확률, 패배 피해, PvP/PvE 처리 (spec §5.5, §5.9)."""
import math

import numpy as np

from tftrl import config
from tftrl.board import board_power, cc_reduction
from tftrl.player import PlayerState, add_gold, aug_sum
from tftrl.pool import sample_component


def win_prob(pa: float, pb: float, k: float) -> float:
    if pa <= 0 and pb <= 0:
        return 0.5
    a, b = pa ** k, pb ** k
    return a / (a + b)


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def loss_damage(stage: int, p_win: float, p_lose: float, winner_level: int) -> int:
    ratio = (p_win - p_lose) / p_win if p_win > 0 else 0.0
    ratio = min(1.0, max(0.0, ratio)) ** config.LOSS_RATIO_EXP
    if config.ENV_VERSION >= 2:  # F3: 근소한 승리에도 승자 기물 일부는 살아남는다
        base = config.LOSS_SURVIVOR_BASE_V2
        ratio = base + (1 - base) * ratio
    return config.STAGE_DAMAGE[stage] + max(1, _round_half_up(winner_level * ratio))


def _damage_mult(p: PlayerState) -> float:
    """받는 피해 배율(패배의 미학). v2(F2): 전투 전 연패 중(streak ≤ −2, 연패 골드와 같은 기준)일 때만 적용."""
    if config.ENV_VERSION >= 2 and p.streak > -2:
        return 1.0
    m = 1.0
    for a, _ in p.augments:
        m *= a.damage_taken_mult
    return m


def _record_win(p: PlayerState) -> None:
    p.streak = p.streak + 1 if p.streak > 0 else 1
    p.gold += config.WIN_GOLD
    add_gold(p, aug_sum(p, "win_gold"))


def _record_loss(p: PlayerState, damage: int) -> None:
    p.streak = p.streak - 1 if p.streak < 0 else -1
    p.hp -= damage


def resolve_pvp(a: PlayerState, b: PlayerState, stage: int, k: float, rng: np.random.Generator,
                ghost: bool = False) -> int:
    """a vs b. 승자 pid 반환. ghost=True면 b는 복제본이라 b의 상태(체력·연속·골드)는 바뀌지 않는다."""
    pa = board_power(a) * (1 - cc_reduction(b))
    pb = board_power(b) * (1 - cc_reduction(a))
    if rng.random() < win_prob(pa, pb, k):
        winner, loser, pw, pl = a, b, pa, pb
    else:
        winner, loser, pw, pl = b, a, pb, pa
    damage = _round_half_up(loss_damage(stage, pw, pl, winner.level) * _damage_mult(loser))
    if not (ghost and winner is b):
        _record_win(winner)
    if not (ghost and loser is b):
        _record_loss(loser, damage)
    return winner.pid


def resolve_pve(p: PlayerState, stage_round: tuple[int, int], k: float, rng: np.random.Generator) -> bool:
    """몬스터전: 승리 시 재료 1개(1-4는 2개), 패배 시 50% 확률로 1개. 피해·연속 변화 없음."""
    table = config.PVE_POWER_V2 if config.ENV_VERSION >= 2 else config.PVE_POWER
    monster = table[stage_round] * (1 - cc_reduction(p))
    won = rng.random() < win_prob(board_power(p), monster, k)
    if won:
        n = 2 if stage_round == (1, 4) else 1
    else:
        n = 1 if rng.random() < 0.5 else 0
    for _ in range(n):
        p.components.append(sample_component(rng))
    return won
