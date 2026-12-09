"""게임 리플레이 기록기: 한 판의 라운드별 스냅샷과 순서 있는 이벤트를 dict(JSON 가능)로 남긴다.

시뮬레이터 코드는 건드리지 않는다. 기록하는 동안만(`_patched` 컨텍스트) lobby·player 모듈의 함수와 Lobby 메서드를
감싸서(monkeypatch) 호출 전후 상태를 비교해 이벤트를 만들고, 끝나면 원래 함수로 되돌린다. 감싸기는 난수를 쓰지 않고
순수 함수(board_power, cc_reduction, win_prob)만 부르므로 게임 진행은 기록하지 않을 때와 같다.

유일한 차이: 에이전트가 탈락해도 로비를 끝까지 진행한다(`Lobby._external = False`). 에이전트 순위는 탈락 시점에
확정되므로 evaluate.py 결과와 같고, 나머지 7명의 최종 순위까지 볼 수 있다.

리플레이 구조 (키 이름은 용량 때문에 짧다):
- meta: 정책·시드·로비, players(이름), units/items/components/augments/lines 표, tier_pattern
- rounds[i]: stage, round, kind(pve/pvp/carousel), start(라운드 시작 스냅샷 8명), events,
  combat(전투 직전 스냅샷, 회전초밥 라운드는 None), combat_at(전투 이벤트 시작 index)
- result: placements[pid], final(게임 종료 스냅샷)
- 이벤트 공통: t(종류), p(플레이어), fx([[pid, 골드 변화, 체력 변화], ...]), g(행동 후 골드)
"""
from contextlib import contextmanager

import numpy as np

from tftrl import combat as combat_mod
from tftrl import config
from tftrl import lobby as lobby_mod
from tftrl import player as player_mod
from tftrl.actions import COMPONENTS, Phase, decode_round
from tftrl.augments import AUGMENTS
from tftrl.board import assign_items, board_power, board_units, cc_reduction
from tftrl.bots import BOT_TYPES
from tftrl.env import TFTEnv
from tftrl.items import RECIPE, Component, Item
from tftrl.player import LINE_TARGETS, N_LINES, interest, streak_bonus
from tftrl.units import ROLE_NAMES, UNITS, Role

KIND = {(s, r): k for s, r, k in lobby_mod.SCHEDULE}
ITEM_NAMES = {Item.AD_CARRY_ITEM: "AD 딜템", Item.AP_CARRY_ITEM: "AP 딜템", Item.HYBRID_ITEM: "하이브리드템",
              Item.AD_BRUISER_ITEM: "AD 브루저템", Item.AP_BRUISER_ITEM: "AP 브루저템", Item.TANK_ITEM: "탱템"}
COMPONENT_NAMES = {Component.AD: "AD 재료", Component.AP: "AP 재료", Component.DEF: "방어 재료"}
LINE_NAMES = ["리롤-AD", "리롤-AP", "4코-AD", "4코-AP", "고밸류-AD", "고밸류-AP"]
ROLL_NAMES = ["리롤 안 함", "50 초과분 리롤", "20까지 리롤", "0까지 리롤"]
TIER_NAMES = ["실버", "골드", "프리즘"]
BOT_LABELS = {"reroll": "리롤봇", "fourcost": "4코봇", "highvalue": "고밸류봇", "fasthv": "빠른고밸류봇",
              "random": "랜덤봇"}


def _r(x: float) -> float:
    return round(float(x), 3)


def snapshot_player(p) -> dict:
    units = board_units(p)
    alloc = assign_items(units, p.items, frozenset(LINE_TARGETS[p.line][:2]))
    return {
        "pid": p.pid, "hp": int(p.hp), "gold": int(p.gold), "level": p.level, "xp": p.xp, "streak": p.streak,
        "line": p.line, "loss": bool(p.loss_mode), "alive": bool(p.alive), "free": p.free_rerolls,
        "copies": [[int(u), int(p.copies[u])] for u in np.flatnonzero(p.copies)],
        "board": [[u.id, star, [i.value for i in its]] for (u, star), its in zip(units, alloc)],
        "bp": _r(board_power(p)),
        "augs": [[a.id, t] for a, t in p.augments],
        "comps": [c.value for c in p.components],
        "items": [i.value for i in p.items],
    }


class _Recorder:
    def __init__(self):
        self.lobby = None
        self.rounds: list[dict] = []
        self.cur: dict | None = None
        self.roll: dict | None = None  # roll_until 진행 중: {"pid", "free"(직전 무료 리롤 수)}
        self.call_events: list[dict] | None = None  # shop_and_buy 한 번 안의 buy/sell

    def snapshot(self) -> list[dict]:
        return [snapshot_player(p) for p in self.lobby.players]

    def sync(self) -> None:
        """로비가 새 라운드에 들어갔으면 (상태를 바꾸기 전에) 라운드 기록을 연다."""
        sr = (self.lobby.stage, self.lobby.round)
        if self.cur is None or (self.cur["stage"], self.cur["round"]) != sr:
            self.cur = {"stage": sr[0], "round": sr[1], "kind": KIND[sr], "start": self.snapshot(),
                        "combat": None, "combat_at": None, "events": []}
            self.rounds.append(self.cur)

    def emit(self, ev: dict) -> None:
        self.cur["events"].append(ev)
        if self.call_events is not None and ev["t"] in ("buy", "sell"):
            self.call_events.append(ev)

    def mark_combat(self) -> None:
        self.sync()
        if self.cur["combat"] is None:
            self.cur["combat"] = self.snapshot()
            self.cur["combat_at"] = len(self.cur["events"])


def _gold_ev(t: str, p, dg: int, **kw) -> dict:
    return {"t": t, "p": p.pid, **kw, "fx": [[p.pid, int(dg), 0]], "g": int(p.gold)}


@contextmanager
def _patched(rec: _Recorder):
    L, P = lobby_mod, player_mod
    saved_mod = {(L, n): getattr(L, n) for n in ("grant_income", "add_xp", "shop_and_buy", "roll_until",
                                                  "buy_xp_to_next_level", "craft_item", "apply_augment",
                                                  "resolve_pve", "resolve_pvp")}
    saved_mod.update({(P, n): getattr(P, n) for n in ("shop_and_buy", "_buy", "sell_unit")})
    Lobby = L.Lobby
    saved_cls = {n: getattr(Lobby, n) for n in ("__init__", "_decide", "run_pvp", "resolve_eliminations")}
    o = {n: f for (_, n), f in saved_mod.items()}
    o_shop = saved_mod[(P, "shop_and_buy")]

    def init(self, *a, **kw):
        saved_cls["__init__"](self, *a, **kw)
        self._external = False  # 에이전트 탈락 후에도 끝까지 진행 (위 docstring)
        rec.lobby = self

    def grant_income(p, stage, rnd):
        rec.sync()
        base = config.EARLY_INCOME.get((stage, rnd), config.BASE_INCOME)
        it, sb, g0 = interest(p), streak_bonus(p.streak), p.gold
        o["grant_income"](p, stage, rnd)
        dg = p.gold - g0
        rec.emit(_gold_ev("income", p, dg, base=base, int=it, streak=sb, aug=int(dg - base - it - sb)))

    def add_xp(p, n):
        rec.sync()
        o["add_xp"](p, n)
        rec.emit({"t": "xp", "p": p.pid, "n": n, "lv": p.level, "xp": p.xp})

    def shop_and_buy(p, pool, shop, stage=None):
        rec.sync()
        kind, dg = "shop", 0
        if rec.roll is not None and rec.roll["pid"] == p.pid:
            if p.free_rerolls < rec.roll["free"]:
                kind = "free"
            else:
                kind, dg = "roll", -config.ROLL_COST
            rec.roll["free"] = p.free_rerolls
        rec.emit(_gold_ev("shop", p, dg, k=kind, slots=[int(u) for u in shop]))
        expected = p.copies.copy()
        rec.call_events = []
        try:
            o_shop(p, pool, shop, stage)
            for ev in rec.call_events:
                if ev["t"] == "buy":
                    expected[ev["u"]] += 1
                else:
                    expected[ev["u"]] = 0
        finally:
            rec.call_events = None
        for u in np.flatnonzero(p.copies - expected):  # 리롤 도우미의 무료 사본
            rec.emit({"t": "extra", "p": p.pid, "u": int(u), "n": int(p.copies[u] - expected[u])})

    def _buy(p, pool, uid):
        g0 = p.gold
        o["_buy"](p, pool, uid)
        rec.emit(_gold_ev("buy", p, p.gold - g0, u=int(uid)))

    def sell_unit(p, pool, uid):
        n, g0 = int(p.copies[uid]), p.gold
        o["sell_unit"](p, pool, uid)
        if n:
            rec.emit(_gold_ev("sell", p, p.gold - g0, u=int(uid), n=n))

    def roll_until(p, pool, floor, max_rolls=60, stage=None):
        rec.sync()
        rec.roll = {"pid": p.pid, "free": p.free_rerolls}
        try:
            n = o["roll_until"](p, pool, floor, max_rolls, stage)
        finally:
            rec.roll = None
        if n:
            rec.emit({"t": "rolled", "p": p.pid, "n": n})
        return n

    def buy_xp_to_next_level(p):
        rec.sync()
        g0 = p.gold
        o["buy_xp_to_next_level"](p)
        if p.gold != g0:
            rec.emit(_gold_ev("levelup", p, p.gold - g0, lv=p.level, xp=p.xp))

    def craft_item(p, item):
        rec.sync()
        o["craft_item"](p, item)
        rec.emit({"t": "craft", "p": p.pid, "item": item.value, "from": [c.value for c in RECIPE[item]]})

    def apply_augment(p, aug, tier, rng):
        rec.sync()
        g0, nc, ni = p.gold, len(p.components), len(p.items)
        o["apply_augment"](p, aug, tier, rng)
        offer = rec.lobby.augment_offers[-1]
        rec.emit(_gold_ev("augment", p, p.gold - g0, a=aug.id, tier=tier, offers=offer["offers"], lv=p.level,
                          xp=p.xp, new_comps=[c.value for c in p.components[nc:]],
                          new_items=[i.value for i in p.items[ni:]], free=p.free_rerolls))

    def resolve_pve(p, sr, k, rng):
        rec.mark_combat()
        pw = board_power(p)
        mon = (config.PVE_POWER_V2 if config.ENV_VERSION >= 2 else config.PVE_POWER)[sr] * (1 - cc_reduction(p))
        prob = combat_mod.win_prob(pw, mon, k)
        nc = len(p.components)
        won = o["resolve_pve"](p, sr, k, rng)
        rec.emit({"t": "pve", "p": p.pid, "pw": _r(pw), "mon": _r(mon), "prob": _r(prob), "won": bool(won),
                  "drops": [c.value for c in p.components[nc:]]})
        return won

    def resolve_pvp(a, b, stage, k, rng, ghost=False):
        rec.mark_combat()
        pa = board_power(a) * (1 - cc_reduction(b))
        pb = board_power(b) * (1 - cc_reduction(a))
        prob = combat_mod.win_prob(pa, pb, k)
        before = {q.pid: (q.gold, q.hp) for q in (a, b)}
        w = o["resolve_pvp"](a, b, stage, k, rng, ghost=ghost)
        sides = (a,) if ghost else (a, b)
        fx = [[q.pid, int(q.gold - before[q.pid][0]), int(q.hp - before[q.pid][1])] for q in sides]
        dmg = max(before[q.pid][1] - q.hp for q in sides)
        rec.emit({"t": "pvp", "a": a.pid, "b": b.pid, "ghost": bool(ghost), "pa": _r(pa), "pb": _r(pb),
                  "prob": _r(prob), "win": int(w), "dmg": int(dmg), "hp": [int(a.hp), int(b.hp)], "fx": fx})
        return w

    def _decide(self, p, phase, extra):
        rec.sync()
        a = yield from saved_cls["_decide"](self, p, phase, extra)
        if phase == Phase.ROUND:
            ra = decode_round(a)
            rec.emit({"t": "decision", "p": p.pid, "lu": ra.level_up, "roll": ra.roll_mode, "line": ra.line,
                      "loss": ra.loss_mode})
        elif phase == Phase.CAROUSEL:
            left = extra["carousel_left"]
            rec.emit({"t": "carousel", "p": p.pid, "left": [c.value for c in left],
                      "pick": COMPONENTS[a].value if left else None})
        return a

    def run_pvp(self, stage):
        rec.mark_combat()
        saved_cls["run_pvp"](self, stage)

    def resolve_eliminations(self, start_hp):
        rec.sync()
        dead = saved_cls["resolve_eliminations"](self, start_hp)
        if dead:
            rec.emit({"t": "eliminate", "pids": dead, "place": [self._placements[d] for d in dead]})
        return dead

    new = {"grant_income": grant_income, "add_xp": add_xp, "shop_and_buy": shop_and_buy, "roll_until": roll_until,
           "buy_xp_to_next_level": buy_xp_to_next_level, "craft_item": craft_item, "apply_augment": apply_augment,
           "resolve_pve": resolve_pve, "resolve_pvp": resolve_pvp, "_buy": _buy, "sell_unit": sell_unit}
    new_cls = {"__init__": init, "_decide": _decide, "run_pvp": run_pvp,
               "resolve_eliminations": resolve_eliminations}
    try:
        for mod, n in saved_mod:
            setattr(mod, n, new[n])
        for n, f in new_cls.items():
            setattr(Lobby, n, f)
        yield rec
    finally:
        for (mod, n), f in saved_mod.items():
            setattr(mod, n, f)
        for n, f in saved_cls.items():
            setattr(Lobby, n, f)


# ------------------------------------------------------------------ 정책 (evaluate.py와 같은 규칙)
def make_policy(spec: str, device: str | None = "cpu"):
    """act(envs, obs[n], masks[n]) -> actions[n]. `bot:<name>`은 에이전트 자리에 규칙 봇, 그 외는 model.pt(greedy)."""
    if spec.startswith("bot:"):
        bot = BOT_TYPES[spec[4:]]()

        def act(envs, obs, masks):
            return [bot.act(env._decision[0], env.agent, env._decision[1], m, env.lobby.rng)
                    for env, m in zip(envs, masks)]
        return act
    import torch
    from tftrl.agents.dqn import DQNAgent, DQNConfig
    from tftrl.agents.ppo import PPOAgent, PPOConfig
    from tftrl.agents.ppo_mf import PPOMFAgent
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(spec, map_location="cpu")
    cfg = dict(ckpt["cfg"], device=device)
    cfg["hidden"] = tuple(cfg["hidden"])
    if ckpt.get("algo") == "ppo_mf":
        agent = PPOMFAgent(ckpt["obs_dim"], ckpt["n_actions"], PPOConfig(**cfg))
    elif "net" in ckpt:
        agent = PPOAgent(ckpt["obs_dim"], ckpt["n_actions"], PPOConfig(**cfg))
    else:
        agent = DQNAgent(ckpt["obs_dim"], ckpt["n_actions"], DQNConfig(**cfg))
    agent.load(spec)

    def act(envs, obs, masks):
        out = agent.act(obs, masks, greedy=True)
        return out[0] if isinstance(out, tuple) else out
    return act


def _player_names(policy_name: str, bots: list[str]) -> list[str]:
    names = [f"에이전트 ({policy_name})"]
    for i, b in enumerate(bots):
        label = BOT_LABELS[b]
        if bots.count(b) > 1:
            label += f" {bots[:i + 1].count(b)}"
        names.append(label)
    return names


def _meta(env: TFTEnv, seed: int, policy_name: str) -> dict:
    return {
        "version": 1, "policy": policy_name, "seed": seed, "lobby": env.lobby_name, "bots": list(env.bot_names),
        "players": _player_names(policy_name, env.bot_names),
        "units": [{"id": u.id, "cost": u.cost, "role": u.role.value, "name": u.name} for u in UNITS],
        "roles": [ROLE_NAMES[r] for r in Role],
        "items": [ITEM_NAMES[i] for i in Item], "components": [COMPONENT_NAMES[c] for c in Component],
        "augments": [{"id": a.id, "name": a.name, "tags": sorted(a.tags)} for a in AUGMENTS],
        "tiers": TIER_NAMES, "tier_pattern": list(env.lobby.tier_pattern),
        "lines": LINE_NAMES, "line_targets": [LINE_TARGETS[i] for i in range(N_LINES)], "rolls": ROLL_NAMES,
        "start_hp": config.START_HP, "max_level": config.MAX_LEVEL,
        "level_xp": {str(k): v for k, v in config.LEVEL_XP.items()},
        "max_star": {str(k): v for k, v in config.MAX_STAR_BY_COST.items()},
    }


def record_game(act, seed: int, lobby: str = "default", policy_name: str = "", win_k: float = config.WIN_K) -> dict:
    """정책 `act`(make_policy 형식)로 TFTEnv 한 판(시드 = evaluate.py의 seed + game)을 진행하며 리플레이를 만든다."""
    env = TFTEnv(lobby=lobby, win_k=win_k)
    rec = _Recorder()
    with _patched(rec):
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            a = act([env], obs[None], info["action_mask"][None])[0]
            obs, _, done, _, info = env.step(int(a))
    placements = env.lobby.placements()
    assert placements[0] == info["placement"]
    return {"meta": _meta(env, seed, policy_name), "rounds": rec.rounds,
            "result": {"placements": [placements[i] for i in range(lobby_mod.N_PLAYERS)], "final": rec.snapshot()}}
