"""행동 인코딩과 phase별 마스크 (spec §7.1). 단일 이산 행동 공간 96."""
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from tftrl import config
from tftrl.items import Component, Item, craft
from tftrl.player import PlayerState

ACTION_DIM = 96
ITEMS = list(Item)
COMPONENTS = list(Component)
HOLD_ACTION = 6  # CRAFT phase "보류"


class Phase(IntEnum):
    ROUND = 0
    AUGMENT = 1
    CRAFT = 2
    CAROUSEL = 3


@dataclass(frozen=True)
class RoundAction:
    level_up: bool
    roll_mode: int  # 0..3 → player.ROLL_FLOORS
    line: int  # 0..5 (kind*2 + dmg)
    loss_mode: bool


def decode_round(a: int) -> RoundAction:
    return RoundAction(bool(a // 48), (a % 48) // 12, (a % 12) // 2, bool(a % 2))


def encode_round(ra: RoundAction) -> int:
    return int(ra.level_up) * 48 + ra.roll_mode * 12 + ra.line * 2 + int(ra.loss_mode)


def craftable_items(p: PlayerState) -> set[Item]:
    counts = {c: p.components.count(c) for c in COMPONENTS}
    out = set()
    for a in COMPONENTS:
        for b in COMPONENTS:
            if (a == b and counts[a] >= 2) or (a != b and counts[a] >= 1 and counts[b] >= 1):
                out.add(craft(a, b))
    return out


def is_pve_round(stage: int | None, rnd: int | None) -> bool:
    """몬스터(PvE) 라운드: 1-2~1-4와 x-7 (lobby.SCHEDULE과 같은 규칙)."""
    return stage == 1 or rnd == 7


def action_mask(phase: Phase, p: PlayerState, ctx: dict) -> np.ndarray:
    m = np.zeros(ACTION_DIM, dtype=bool)
    if phase == Phase.ROUND:
        m[:48] = True
        if p.level < config.MAX_LEVEL:
            m[48:] = True
        if config.ENV_VERSION >= 3 and is_pve_round(ctx.get("stage"), ctx.get("round")):
            m[1::2] = False  # v2.1: PvE 라운드에서 연패 운영(홀수 인덱스) 금지
    elif phase == Phase.AUGMENT:
        m[:len(ctx.get("offers", [None] * 3))] = True
    elif phase == Phase.CRAFT:
        if len(p.items) < config.MAX_ITEMS:
            for item in craftable_items(p):
                m[ITEMS.index(item)] = True
        m[HOLD_ACTION] = True
    elif phase == Phase.CAROUSEL:
        left = ctx.get("carousel_left", [])
        for c in set(left):
            m[COMPONENTS.index(c)] = True
        if not left:
            m[0] = True  # 남은 재료가 없으면 lobby가 "획득 없음"으로 처리
    return m
