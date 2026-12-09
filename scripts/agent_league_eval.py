"""학습된 에이전트끼리 8인 로비 대결 (재학습 없음, 추론만).

    TFTRL_ENV_VERSION=3 uv run python scripts/agent_league_eval.py --config A --games 300 --seed 777000 \
        --out results/v21/agent_vs_agent_A.csv

구성:
  A: DQN s0–s4 + PPO s0–s2 (알고리즘 직접 대결)
  B: DQN s2 × 8 (미러)
  C: DQN s0, s2 + PPO s0, s1 + 봇 fasthv, fourcost, reroll, adaptive_rv2

판마다 좌석 순서를 무작위로 섞는다(그 판의 rng로). 학습 정책은 각 좌석 시점의 관측(encode_obs)으로 greedy 행동.
판마다 8행(좌석별): 정책 이름, 최종 순위, 최종 라인, 최종 레벨, 연패 모드 PvP 사용 수(ROUND 결정 중 loss_mode),
탈락 라운드, 게임 종료 라운드, 캐리 최고 성급·라인 완성 여부(탈락자는 탈락 직전, 생존자는 종료 시점).
"""
import argparse
import csv
import time

import numpy as np

from tftrl import config
from tftrl.actions import Phase, decode_round
from tftrl.bots import BOT_TYPES
from tftrl.env import encode_obs
from tftrl.lobby import N_PLAYERS, Lobby
from tftrl.player import LINE_TARGETS, line_progress
from tftrl.replay import make_policy
from tftrl.units import UNITS, star_of

LINE_KINDS = ["reroll", "fourcost", "highvalue"]
DMG_TYPES = ["AD", "AP"]


def _dqn(s):
    return f"runs/v21_main_dqn_s{s}_ranker/model.pt"


def _ppo(s):
    return f"runs/v21_main_ppo_s{s}_ranker/model.pt"


CONFIGS = {
    "A": [(f"dqn_s{s}", _dqn(s)) for s in range(5)] + [(f"ppo_s{s}", _ppo(s)) for s in range(3)],
    "B": [("dqn_s2", _dqn(2))] * 8,
    "C": [("dqn_s0", _dqn(0)), ("dqn_s2", _dqn(2)), ("ppo_s0", _ppo(0)), ("ppo_s1", _ppo(1)),
          ("bot_fasthv", "bot:fasthv"), ("bot_fourcost", "bot:fourcost"), ("bot_reroll", "bot:reroll"),
          ("bot_adaptive_rv2", "bot:adaptive_rv2")],
}


class Seat:
    """Lobby Policy 어댑터: 행동 선택 + 연패 모드 PvP 사용 수 집계."""

    def __init__(self, name: str, spec: str, model_act):
        self.name = name
        self.bot = BOT_TYPES[spec[4:]]() if spec.startswith("bot:") else None
        self.model_act = model_act
        self.lobby: Lobby | None = None
        self.n_loss_mode = 0

    def act(self, phase, p, ctx, mask, rng) -> int:
        if self.bot is not None:
            a = int(self.bot.act(phase, p, ctx, mask, rng))
        else:
            obs = encode_obs(p, self.lobby, phase, ctx)
            a = int(self.model_act(None, obs[None], mask[None])[0])
        if phase == Phase.ROUND and decode_round(a).loss_mode:
            self.n_loss_mode += 1
        return a


def board_stats(p) -> dict:
    carry = LINE_TARGETS[p.line][:2]
    prog = line_progress(p, p.line)
    return {"carry_star_max": max(star_of(int(p.copies[u]), UNITS[u].cost) for u in carry),
            "line_progress": round(prog, 4), "line_complete": int(prog >= 1.0)}


class LeagueLobby(Lobby):
    """탈락 라운드와 탈락 직전 보드(기물이 풀로 반환되기 전)를 기록하는 하위 클래스(게임 규칙은 그대로)."""

    def resolve_eliminations(self, start_hp):
        for p in self.players:
            if p.alive and p.hp <= 0:
                self.final_board[p.pid] = board_stats(p)
        dead = super().resolve_eliminations(start_hp)
        for pid in dead:
            self.elim_round[pid] = f"{self.stage}-{self.round}"
        return dead


def play(config_name: str, n_games: int, seed: int) -> list[dict]:
    specs = CONFIGS[config_name]
    acts = {spec: make_policy(spec, "cpu") for _, spec in specs if not spec.startswith("bot:")}
    rows = []
    t0 = time.time()
    for g in range(n_games):
        rng = np.random.default_rng(seed + g)
        order = [specs[int(i)] for i in rng.permutation(N_PLAYERS)]
        seats = [Seat(n, s, acts.get(s)) for n, s in order]
        lobby = LeagueLobby(seats, rng, win_k=config.WIN_K)
        lobby.elim_round, lobby.final_board = {}, {}
        for s in seats:
            s.lobby = lobby
            if s.bot is not None and hasattr(s.bot, "lobby"):
                s.bot.lobby = lobby  # AdaptiveRv2Bot은 라인 경합을 보려고 로비를 참조
        placements = lobby.run_to_end()
        end_round = f"{lobby.stage}-{lobby.round}"
        for pid, (seat, p) in enumerate(zip(seats, lobby.players)):
            rows.append({
                "config": config_name, "game": g, "seed": seed + g, "seat": pid, "policy": seat.name,
                "placement": placements[pid],
                "final_line": LINE_KINDS[p.line // 2], "final_dmg": DMG_TYPES[p.line % 2], "line_id": p.line,
                "final_level": p.level, "n_loss_mode_rounds": seat.n_loss_mode,
                "elim_round": lobby.elim_round.get(pid, ""), "end_round": end_round,
                **(lobby.final_board.get(pid) or board_stats(p)),
            })
        if (g + 1) % 50 == 0:
            print(f"[{config_name}] {g + 1}/{n_games} games, {time.time() - t0:.0f}s", flush=True)
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=777000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if config.ENV_VERSION != 3:
        raise SystemExit("set TFTRL_ENV_VERSION=3 (v2.1 models)")
    rows = play(args.config, args.games, args.seed)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
