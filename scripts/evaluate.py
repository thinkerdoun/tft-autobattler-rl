"""정책 평가: 게임당 1행 CSV + 에이전트 결정 로그 CSV(`<tag>_decisions.csv`).

    uv run python scripts/evaluate.py --policy runs/<name>/model.pt --lobby default --games 1000 --out results/eval/<tag>.csv
    uv run python scripts/evaluate.py --policy bot:reroll --lobby default --games 1000 --out results/eval/bot_reroll.csv

게임 g의 시드 = --seed + g (정책과 무관하게 같은 판 집합). 학습된 모델은 greedy, `bot:<name>`은 에이전트 자리에
해당 규칙 봇을 쓴다. 여러 판을 lockstep으로 진행해 신경망 정책의 순전파를 묶는다(결과는 묶음 크기와 무관).

게임당 열 정의:
- augments / aug_tiers: 최종 보유 증강 이름(;구분) / 등급 index(0 실버, 1 골드, 2 프리즘)를 '-'로 이은 것
- aug_econ_sum, aug_combat_sum: 등급 반영 증강의 econ_score / combat_score 합
- final_line, final_dmg: 마지막 라운드 결정의 라인 종류(reroll/fourcost/highvalue)와 캐리 유형(AD/AP)
- last_pivot_round: 마지막으로 라인(종류×유형 6개)을 바꾼 라운드 결정의 "스테이지-라운드". 끝까지 안 바꿨으면 첫 라운드 결정
- n_loss_mode_rounds: 연패 운영을 고른 라운드 결정 수
- early_power_pct: 2-1 첫 결정 시점 생존한 다른 플레이어 대비 보드파워 백분위(0–100, 연패 감소 제외, TFTEnv info)
- items_ad, items_ap: 최종 보유 AD/AP 재료 수(완성템 안의 재료 포함). items_def_based: 방어 재료가 들어간 완성템 수
- level_at_4_1: 4-1 전투를 치른 레벨(4-1 이전 탈락이면 빈칸)
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from tftrl import config
from tftrl.actions import Phase, decode_round
from tftrl.augments import combat_score, econ_score
from tftrl.bots import BOT_TYPES, LOBBIES
from tftrl.env import TFTEnv
from tftrl.items import RECIPE, Component
from tftrl.logging_utils import CSVLogger

LINE_KINDS = ["reroll", "fourcost", "highvalue"]
DMG_TYPES = ["AD", "AP"]
GAME_FIELDS = [
    "game", "seed", "placement", "reward_ranker", "augments", "aug_tiers", "aug_tier_sum", "got_free_reroll_aug",
    "aug_econ_sum", "aug_combat_sum", "final_line", "final_dmg", "last_pivot_round", "n_loss_mode_rounds",
    "early_power_pct", "items_ad", "items_ap", "items_def_based", "final_level", "level_at_4_1",
]
DECISION_FIELDS = [
    "game", "stage", "round", "phase", "action", "level_up", "roll_mode", "chosen_line", "chosen_dmg",
    "chosen_loss_mode", "gold", "hp", "level", "xp", "streak", "line", "loss_mode", "free_rerolls",
    "items", "components", "augments", "board_power",
]


# ------------------------------------------------------------------ 정책: act(envs, obs[n], masks[n]) -> actions[n]
def agent_policy(agent):
    """DQNAgent/PPOAgent → greedy 정책."""
    def act(envs, obs, masks):
        out = agent.act(obs, masks, greedy=True)
        return out[0] if isinstance(out, tuple) else out  # PPO는 (actions, logp, value)
    return act


def bot_policy(name: str):
    """에이전트 자리에 규칙 봇. 봇 난수는 로비 난수(다른 봇과 같은 rng)를 쓴다."""
    bot = BOT_TYPES[name]()

    def act(envs, obs, masks):
        # TFTEnv는 현재 결정 (phase, ctx)를 _decision에 들고 있다 (봇 규칙은 관측 벡터가 아니라 상태를 본다)
        return [bot.act(env._decision[0], env.agent, env._decision[1], m, env.lobby.rng)
                for env, m in zip(envs, masks)]
    return act


def load_agent(path, device: str | None = None):
    """model.pt(체크포인트 키로 DQN/PPO/PPO-MF 판별)를 읽어 에이전트를 만든다."""
    import torch
    from tftrl.agents.dqn import DQNAgent, DQNConfig
    from tftrl.agents.ppo import PPOAgent, PPOConfig
    from tftrl.agents.ppo_mf import PPOMFAgent
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location="cpu")
    cfg = dict(ckpt["cfg"], device=device)
    cfg["hidden"] = tuple(cfg["hidden"])
    if ckpt.get("algo") == "ppo_mf":
        agent = PPOMFAgent(ckpt["obs_dim"], ckpt["n_actions"], PPOConfig(**cfg))
    elif "net" in ckpt:
        agent = PPOAgent(ckpt["obs_dim"], ckpt["n_actions"], PPOConfig(**cfg))
    else:
        agent = DQNAgent(ckpt["obs_dim"], ckpt["n_actions"], DQNConfig(**cfg))
    agent.load(path)
    return agent


def make_policy(spec: str, device: str | None = None):
    if spec.startswith("bot:"):
        name = spec[4:]
        if name not in BOT_TYPES:
            raise ValueError(f"unknown bot {name!r}; choose from {sorted(BOT_TYPES)}")
        return bot_policy(name)
    return agent_policy(load_agent(spec, device))


# ------------------------------------------------------------------ 게임 진행·요약
def _sr(e: dict) -> tuple[int, int]:
    return e["stage"], e["round"]


def game_row(env: TFTEnv, info: dict) -> dict:
    """끝난 판(reset 전)의 에이전트 최종 상태와 결정 로그로 게임당 1행을 만든다."""
    p = env.agent
    log = info["episode_log"]
    placement = int(info["placement"])
    tiers = [t for _, t in p.augments]
    names = [a.name for a, _ in p.augments]
    rounds = [e for e in log if e["phase"] == Phase.ROUND.name]
    lines = [decode_round(e["action"]).line for e in rounds]
    last_pivot = ""
    if rounds:
        k = len(lines) - 1
        while k > 0 and lines[k - 1] == lines[-1]:
            k -= 1
        last_pivot = "{}-{}".format(*_sr(rounds[k]))
    after_41 = [e for e in log if _sr(e) > (4, 1)]
    if after_41:  # 4-2는 증강 라운드라 첫 결정이 수입·XP 전 → 4-1 전투 레벨
        level_41 = after_41[0]["level"]
    elif any(_sr(e) == (4, 1) and e["phase"] == Phase.ROUND.name for e in log):
        level_41 = p.level  # 4-1에서 탈락
    else:
        level_41 = math.nan
    comps = list(p.components) + [c for it in p.items for c in RECIPE[it]]
    return {
        "placement": placement,
        "reward_ranker": config.REWARD_TABLES["ranker"][placement - 1],
        "augments": ";".join(names),
        "aug_tiers": "-".join(str(t) for t in tiers),
        "aug_tier_sum": sum(tiers),
        "got_free_reroll_aug": int("리롤 뭉치" in names),
        "aug_econ_sum": round(sum(econ_score(a) for a, _ in p.augments), 4),
        "aug_combat_sum": round(sum(combat_score(a) for a, _ in p.augments), 4),
        "final_line": LINE_KINDS[p.line // 2],
        "final_dmg": DMG_TYPES[p.line % 2],
        "last_pivot_round": last_pivot,
        "n_loss_mode_rounds": sum(decode_round(e["action"]).loss_mode for e in rounds),
        "early_power_pct": info["early_power_pct"],
        "items_ad": comps.count(Component.AD),
        "items_ap": comps.count(Component.AP),
        "items_def_based": sum(Component.DEF in RECIPE[it] for it in p.items),
        "final_level": p.level,
        "level_at_4_1": level_41,
    }


def decision_rows(game: int, log: list[dict]) -> list[dict]:
    rows = []
    for e in log:
        row = {**e, "game": game, "items": ";".join(e["items"]), "components": ";".join(e["components"]),
               "augments": ";".join(f"{n}:{t}" for n, t in e["augments"]),
               "board_power": round(e["board_power"], 4), "loss_mode": int(e["loss_mode"])}
        if e["phase"] == Phase.ROUND.name:
            ra = decode_round(e["action"])
            row.update(level_up=int(ra.level_up), roll_mode=ra.roll_mode, chosen_line=LINE_KINDS[ra.line // 2],
                       chosen_dmg=DMG_TYPES[ra.line % 2], chosen_loss_mode=int(ra.loss_mode))
        rows.append(row)
    return rows


def play_games(act, n_games: int, seed: int, env_kwargs: dict | None = None, batch: int = 32,
               keep_decisions: bool = True) -> tuple[list[dict], list[dict]]:
    """n_games판을 최대 batch개씩 lockstep 진행. 반환: (게임 행 리스트(게임 순), 결정 행 리스트)."""
    env_kwargs = env_kwargs or {}
    envs = [TFTEnv(**env_kwargs) for _ in range(min(batch, n_games))]
    obs, masks, game_of = [None] * len(envs), [None] * len(envs), [-1] * len(envs)
    next_game = 0
    results: dict[int, tuple[dict, list[dict]]] = {}

    def start(i: int) -> bool:
        nonlocal next_game
        if next_game >= n_games:
            return False
        game_of[i] = next_game
        obs[i], info = envs[i].reset(seed=seed + next_game)
        masks[i] = info["action_mask"]
        next_game += 1
        return True

    active = [i for i in range(len(envs)) if start(i)]
    while active:
        actions = act([envs[i] for i in active], np.stack([obs[i] for i in active]),
                      np.stack([masks[i] for i in active]))
        still = []
        for i, a in zip(active, actions):
            obs[i], _, done, _, info = envs[i].step(int(a))
            if not done:
                masks[i] = info["action_mask"]
                still.append(i)
                continue
            g = game_of[i]
            row = {"game": g, "seed": seed + g, **game_row(envs[i], info)}
            results[g] = (row, decision_rows(g, info["episode_log"]) if keep_decisions else [])
            if start(i):
                still.append(i)
        active = still
    games = [results[g][0] for g in range(n_games)]
    decisions = [d for g in range(n_games) for d in results[g][1]]
    return games, decisions


def summarize(games: list[dict]) -> dict:
    p = np.array([g["placement"] for g in games])
    return {"mean_placement": float(p.mean()), "top4": float((p <= 4).mean()),
            "win": float((p == 1).mean()), "bot2": float((p >= 7).mean())}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy", required=True, help="runs/<name>/model.pt 또는 bot:<reroll|fourcost|highvalue|random>")
    ap.add_argument("--lobby", default="default", choices=sorted(LOBBIES))
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--win-k", type=float, default=config.WIN_K)
    ap.add_argument("--batch", type=int, default=32, help="동시에 진행할 판 수 (결과에 영향 없음)")
    ap.add_argument("--device", default=None, help="기본: cuda 가능하면 cuda")
    ap.add_argument("--out", required=True, help="results/eval/<tag>.csv")
    args = ap.parse_args(argv)

    t0 = time.time()
    act = make_policy(args.policy, args.device)
    games, decisions = play_games(act, args.games, args.seed, {"lobby": args.lobby, "win_k": args.win_k},
                                  batch=args.batch)
    out = Path(args.out)
    with CSVLogger(out, GAME_FIELDS) as w:
        for row in games:
            w.log(row)
    with CSVLogger(out.with_name(out.stem + "_decisions.csv"), DECISION_FIELDS) as w:
        for row in decisions:
            w.log(row)
    s = summarize(games)
    print(f"{args.policy} on {args.lobby}: {args.games} games, mean placement {s['mean_placement']:.3f}, "
          f"top4 {s['top4']:.3f}, win {s['win']:.3f}, bot2 {s['bot2']:.3f} ({time.time() - t0:.1f}s) -> {out}")


if __name__ == "__main__":
    sys.exit(main())
