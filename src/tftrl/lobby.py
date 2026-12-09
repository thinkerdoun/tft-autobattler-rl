"""8인 로비: 스케줄 진행, 증강 제시, 회전초밥, 전투, 탈락·순위.

게임 진행은 제너레이터(`_run`)로 구현한다. 외부(에이전트) 결정이 필요하면 제너레이터가 멈추고
`next_decision()`이 (Phase, ctx)를 돌려준다. `apply_agent_action(a)` 후 다시 `next_decision()`을 부르면 이어서 진행.
"""
from typing import Protocol

import numpy as np

from tftrl import config
from tftrl.actions import (
    ACTION_DIM, COMPONENTS, HOLD_ACTION, ITEMS, Phase, RoundAction, action_mask, decode_round,
)
from tftrl.augments import active_augments, sample_tier_pattern, scaled
from tftrl.board import board_power
from tftrl.combat import resolve_pve, resolve_pvp
from tftrl.items import RECIPE, Item
from tftrl.player import (
    ROLL_FLOORS, PlayerState, add_xp, apply_augment, buy_xp_to_next_level, grant_income, return_all_units,
    roll_until, shop_and_buy,
)
from tftrl.pool import UnitPool, sample_component


def _build_schedule() -> list[tuple[int, int, str]]:
    sched = [(1, 2, "pve"), (1, 3, "pve"), (1, 4, "pve")]
    for stage in range(2, config.MAX_STAGE + 1):
        for rnd in range(1, 8):
            if stage == config.MAX_STAGE and rnd == 7:
                break
            kind = "carousel" if rnd == 4 else "pve" if rnd == 7 else "pvp"
            sched.append((stage, rnd, kind))
    return sched


SCHEDULE: list[tuple[int, int, str]] = _build_schedule()
AUGMENT_ROUNDS: list[tuple[int, int]] = [(2, 1), (3, 2), (4, 2)]
N_PLAYERS = 8


class Policy(Protocol):
    def act(self, phase: Phase, p: PlayerState, ctx: dict, mask: np.ndarray, rng: np.random.Generator) -> int: ...


def craft_item(p: PlayerState, item: Item) -> None:
    for c in RECIPE[item]:
        p.components.remove(c)
    p.items.append(item)


class Lobby:
    def __init__(self, policies: list[Policy | None], rng: np.random.Generator,
                 win_k: float = config.WIN_K, bot_noise: float = 0.0):
        if len(policies) != N_PLAYERS:
            raise ValueError(f"need {N_PLAYERS} policies, got {len(policies)}")
        self.policies = list(policies)
        self.rng = rng
        self.win_k = win_k
        self.players = [PlayerState(pid=i) for i in range(N_PLAYERS)]
        self.pool = UnitPool(rng)
        if bot_noise > 0:
            for p, pol in zip(self.players, self.policies):
                if pol is not None:
                    p.power_noise = float(np.exp(rng.normal(0.0, bot_noise)))
        self.tier_pattern = sample_tier_pattern(rng)
        self.log: list[dict] = []  # 에이전트(외부 제어 index 0)의 매 결정
        self.augment_offers: list[dict] = []  # 모든 플레이어의 증강 제시 기록
        self.stage, self.round = SCHEDULE[0][:2]
        self.current_mask: np.ndarray | None = None
        self.finished = False
        self._placements: dict[int, int] = {}
        self._external = self.policies[0] is None
        self._pending: tuple[Phase, dict] | None = None
        self._action: int | None = None
        self._gen = self._run()

    # ------------------------------------------------------------ 외부 인터페이스
    def next_decision(self) -> tuple[Phase, dict] | None:
        """에이전트 결정이 필요할 때까지 진행. 에이전트 탈락 또는 게임 종료면 None."""
        if self._pending is not None:
            return self._pending
        if self.finished:
            return None
        try:
            phase, ctx, mask = self._gen.send(self._action)
        except StopIteration:
            self.finished = True
            self.current_mask = None
            return None
        self._action = None
        self._pending = (phase, ctx)
        self.current_mask = mask
        return self._pending

    def apply_agent_action(self, a: int) -> None:
        if self._pending is None:
            raise RuntimeError("no pending agent decision; call next_decision() first")
        a = int(a)
        if not (0 <= a < ACTION_DIM) or not self.current_mask[a]:
            raise ValueError(f"action {a} is not allowed by the current mask")
        phase, _ = self._pending
        p = self.players[0]
        self.log.append({
            "stage": self.stage, "round": self.round, "phase": phase.name, "action": a,
            "gold": p.gold, "hp": p.hp, "level": p.level, "xp": p.xp, "streak": p.streak, "line": p.line,
            "loss_mode": p.loss_mode, "free_rerolls": p.free_rerolls,
            "items": [i.name for i in p.items], "components": [c.name for c in p.components],
            "augments": [(aug.name, tier) for aug, tier in p.augments], "board_power": board_power(p),
        })
        self._action = a
        self._pending = None

    def placements(self) -> dict[int, int]:
        return dict(self._placements)

    def run_to_end(self) -> dict[int, int]:
        """외부 결정이 필요 없는 로비(전원 봇 또는 에이전트 탈락 후)를 끝까지 진행."""
        if self.next_decision() is not None:
            raise RuntimeError("external player still needs to act")
        return self.placements()

    # ------------------------------------------------------------ 게임 진행
    def _decide(self, p: PlayerState, phase: Phase, extra: dict):
        ctx = {"stage": self.stage, "round": self.round, **extra}
        mask = action_mask(phase, p, ctx)
        policy = self.policies[p.pid]
        if policy is None:
            a = yield (phase, ctx, mask)
        else:
            a = int(policy.act(phase, p, ctx, mask, self.rng))
            if not (0 <= a < ACTION_DIM and mask[a]):
                raise ValueError(f"policy of player {p.pid} chose masked action {a} in {phase.name}")
        return a

    def _alive(self) -> list[PlayerState]:
        return [p for p in self.players if p.alive]

    def _run(self):
        for stage, rnd, kind in SCHEDULE:
            self.stage, self.round = stage, rnd
            alive = self._alive()
            start_hp = {p.pid: p.hp for p in alive}
            if (stage, rnd) in AUGMENT_ROUNDS:
                yield from self._augment_round(alive, self.tier_pattern[AUGMENT_ROUNDS.index((stage, rnd))])
            for p in alive:
                grant_income(p, stage, rnd)
                if (stage, rnd) != SCHEDULE[0][:2]:
                    add_xp(p, config.PASSIVE_XP)
            if kind == "carousel":
                yield from self._carousel(alive)
                continue
            for i in self.rng.permutation(len(alive)):
                p = alive[int(i)]
                shop_and_buy(p, self.pool, self.pool.roll_shop(p.level), self.stage)
                while len(p.components) >= 2 and len(p.items) < config.MAX_ITEMS:
                    a = yield from self._decide(p, Phase.CRAFT, {})
                    if a == HOLD_ACTION:
                        break
                    craft_item(p, ITEMS[a])
                a = yield from self._decide(p, Phase.ROUND, {})
                self._apply_round(p, decode_round(a))
            if kind == "pve":
                for p in alive:
                    resolve_pve(p, (stage, rnd), self.win_k, self.rng)
            else:
                self.run_pvp(stage)
            self.resolve_eliminations(start_hp)
            if len(self._alive()) <= 1:
                break
            if self._external and not self.players[0].alive:
                return  # 에이전트 순위 확정 → 나머지는 진행하지 않음
        self._rank_survivors()

    def _augment_round(self, alive: list[PlayerState], tier: int):
        for p in alive:
            held = {aug.id for aug, _ in p.augments}
            avail = [aug for aug in active_augments() if aug.id not in held]
            picks = [avail[int(i)] for i in self.rng.choice(len(avail), size=3, replace=False)]
            self.augment_offers.append({"stage": self.stage, "round": self.round, "pid": p.pid, "tier": tier,
                                        "offers": [aug.id for aug in picks]})
            a = yield from self._decide(p, Phase.AUGMENT, {"offers": [scaled(aug, tier) for aug in picks],
                                                           "tier": tier})
            apply_augment(p, picks[a], tier, self.rng)

    def _carousel(self, alive: list[PlayerState]):
        left = [sample_component(self.rng) for _ in alive]
        keys = self.rng.random(len(alive))
        order = [p for _, _, p in sorted(zip([p.hp for p in alive], keys, alive), key=lambda t: (t[0], t[1]))]
        for p in order:
            a = yield from self._decide(p, Phase.CAROUSEL, {"carousel_left": list(left)})
            if left:
                c = COMPONENTS[a]
                left.remove(c)
                p.components.append(c)

    def _apply_round(self, p: PlayerState, ra: RoundAction) -> None:
        p.line = ra.line
        p.loss_mode = ra.loss_mode
        if ra.level_up:
            buy_xp_to_next_level(p)
        roll_until(p, self.pool, ROLL_FLOORS[ra.roll_mode], stage=self.stage)

    def run_pvp(self, stage: int) -> None:
        """생존자 랜덤 매칭. 홀수면 남는 1명은 랜덤 생존자의 고스트와 싸운다(고스트 원본 상태 불변)."""
        alive = self._alive()
        order = [alive[int(i)] for i in self.rng.permutation(len(alive))]
        for i in range(0, len(order) - 1, 2):
            resolve_pvp(order[i], order[i + 1], stage, self.win_k, self.rng)
        if len(order) % 2 == 1 and len(order) > 1:
            last = order[-1]
            others = order[:-1]
            src = others[int(self.rng.integers(0, len(others)))]
            resolve_pvp(last, src, stage, self.win_k, self.rng, ghost=True)

    def resolve_eliminations(self, start_hp: dict[int, int]) -> list[int]:
        """체력 0 이하 생존자를 탈락 처리. 같은 라운드 탈락자는 남은 순위의 하위를 받고,
        그 안에서는 라운드 시작 체력이 낮은 쪽이 하위(동률 랜덤). 탈락자의 기물은 풀로 반환."""
        dead = [p for p in self.players if p.alive and p.hp <= 0]
        if not dead:
            return []
        n_alive = len(self._alive())
        keys = self.rng.random(len(dead))
        ordered = sorted(zip(dead, keys), key=lambda t: (start_hp.get(t[0].pid, t[0].hp), t[1]))
        for offset, (p, _) in enumerate(ordered):
            self._placements[p.pid] = n_alive - offset
            p.alive = False
            return_all_units(p, self.pool)
        return [p.pid for p, _ in ordered]

    def _rank_survivors(self) -> None:
        alive = self._alive()
        keys = self.rng.random(len(alive))
        ordered = sorted(zip(alive, keys), key=lambda t: (-t[0].hp, t[1]))
        for i, (p, _) in enumerate(ordered):
            self._placements[p.pid] = i + 1
