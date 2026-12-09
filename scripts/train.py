"""DQN/PPO 학습. 저장물: config.json, train_log.csv, eval_curve.csv, checkpoints/step_<n>.pt, model.pt.

    uv run python scripts/train.py --algo ppo --seed 0 --out runs/ppo_s0
    uv run python scripts/train.py --algo dqn --seed 0 --reward symmetric --lobby random --out runs/dqn_sym_rand_s0
    uv run python scripts/train.py --algo ppo_mf --seed 0 --out runs/ppo-mf_ppo_mf_s0_ranker   # 행동 출력 분리 PPO (확장 B1)

총 스텝의 10% 경계를 넘을 때마다 모델을 저장하고 default 로비에서 greedy로 --eval-games판(기본 200, 시드 12345부터
고정)을 평가해 eval_curve.csv에 쓴다. 평가는 학습 vec env와 별도의 in-process env로 돌고, 학습 난수를 건드리지 않는다.
train_log.csv의 wall_time은 알고리즘이 잰 경과 시간이라 중간 평가 시간도 포함한다.
"""
import argparse
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

from evaluate import agent_policy, play_games, summarize
from tftrl import config
from tftrl.logging_utils import CSVLogger, write_json

TRAIN_FIELDS = ["step", "episodes", "mean_placement_100", "top4_rate_100", "loss", "eps_or_entropy", "wall_time"]
MF_FIELDS = ["ent_level", "ent_roll", "ent_line", "ent_loss", "ent_augment", "ent_craft", "ent_carousel"]  # ppo_mf만
EVAL_FIELDS = ["step", "mean_placement", "top4", "win", "bot2"]
EVAL_SEED = 12345  # evaluate.py 기본값과 같은 판 집합
N_CHECKPOINTS = 10
TRAIN_SEED_STRIDE = 1_000_000  # 학습 판 시드 = (seed+1)*1e6 + ... → 평가 시드(12345~)와 겹치지 않음


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--algo", required=True, choices=["dqn", "ppo", "ppo_mf"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward", default="ranker", choices=sorted(config.REWARD_TABLES))
    ap.add_argument("--lobby", default="default", choices=["default", "random"])
    ap.add_argument("--total-steps", type=int, default=500_000, help="에이전트 스텝 수(모든 env 합)")
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None, help="기본: 알고리즘 config 값")
    ap.add_argument("--ent-coef", type=float, default=None, help="PPO/PPO-MF만")
    ap.add_argument("--eps-decay-frac", type=float, default=None, help="DQN만")
    ap.add_argument("--train-every", type=int, default=16, help="DQN만: 전이 N개마다 업데이트 1회")
    ap.add_argument("--win-k", type=float, default=config.WIN_K)
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--device", default=None, help="기본: cuda 가능하면 cuda")
    ap.add_argument("--out", required=True, help="runs/<name>")
    args = ap.parse_args(argv)
    if args.algo == "dqn" and args.ent_coef is not None:
        ap.error("--ent-coef is PPO only")
    if args.algo in ("ppo", "ppo_mf") and args.eps_decay_frac is not None:
        ap.error("--eps-decay-frac is DQN only")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    import torch  # spawn 자식 프로세스가 이 스크립트를 다시 import할 때 torch를 불러오지 않도록 함수 안에서
    from tftrl.actions import ACTION_DIM
    from tftrl.agents.dqn import DQNAgent, DQNConfig
    from tftrl.agents.ppo import PPOAgent, PPOConfig
    from tftrl.agents.ppo_mf import PPOMFAgent
    from tftrl.env import OBS_DIM
    from tftrl.vec_env import make_vec_env

    out = Path(args.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    common = {"total_steps": args.total_steps, "device": device, "seed": args.seed}
    if args.lr is not None:
        common["lr"] = args.lr
    if args.algo in ("ppo", "ppo_mf"):
        extra = {} if args.ent_coef is None else {"ent_coef": args.ent_coef}
        cfg = PPOConfig(**common, **extra)
        agent = (PPOAgent if args.algo == "ppo" else PPOMFAgent)(OBS_DIM, ACTION_DIM, cfg)
    else:
        extra = {} if args.eps_decay_frac is None else {"eps_decay_frac": args.eps_decay_frac}
        # logger 호출을 총 스텝의 1%마다 → 10% 체크포인트 경계를 제때 잡는다
        cfg = DQNConfig(**common, **extra, train_every=args.train_every,
                        log_interval=max(1, args.total_steps // 100))
        agent = DQNAgent(OBS_DIM, ACTION_DIM, cfg)

    env_kwargs = {"reward": args.reward, "lobby": args.lobby, "win_k": args.win_k}
    eval_kwargs = {"lobby": "default", "reward": args.reward, "win_k": args.win_k}
    run_info = {"args": vars(args), "algo_config": asdict(cfg), "env_kwargs": env_kwargs,
                "base_seed": (args.seed + 1) * TRAIN_SEED_STRIDE,
                "eval": {**eval_kwargs, "games": args.eval_games, "seed": EVAL_SEED, "greedy": True},
                "obs_dim": OBS_DIM, "n_actions": ACTION_DIM, "env_version": config.ENV_VERSION,
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(out / "config.json", run_info)

    marks = [math.ceil(args.total_steps * k / N_CHECKPOINTS) for k in range(1, N_CHECKPOINTS + 1)]
    state = {"next": 0}
    act = agent_policy(agent)
    train_log = CSVLogger(out / "train_log.csv", TRAIN_FIELDS + (MF_FIELDS if args.algo == "ppo_mf" else []))
    eval_log = CSVLogger(out / "eval_curve.csv", EVAL_FIELDS)

    def logger(d: dict) -> None:
        step = d["step"]
        train_log.log({**d, "eps_or_entropy": d.get("eps", d.get("entropy", math.nan))})
        if state["next"] >= len(marks) or step < marks[state["next"]]:
            return
        while state["next"] < len(marks) and step >= marks[state["next"]]:
            state["next"] += 1  # 한 번의 로그가 경계 여러 개를 넘으면 평가는 한 번
        agent.save(out / "checkpoints" / f"step_{step}.pt")
        t = time.time()
        games, _ = play_games(act, args.eval_games, EVAL_SEED, eval_kwargs, keep_decisions=False)
        s = summarize(games)
        eval_log.log({"step": step, **s})
        print(f"[{args.algo} s{args.seed}] step {step:>8} | train mean_pl(100) {d['mean_placement_100']:.2f} | "
              f"eval mean_pl {s['mean_placement']:.3f} top4 {s['top4']:.3f} win {s['win']:.3f} "
              f"bot2 {s['bot2']:.3f} | wall {d['wall_time']:.0f}s (eval {time.time() - t:.0f}s)", flush=True)

    t0 = time.time()
    vec_env = make_vec_env(args.n_envs, env_kwargs, base_seed=run_info["base_seed"])
    try:
        agent.learn(vec_env, logger)
    finally:
        vec_env.close()
        train_log.close()
        eval_log.close()
    agent.save(out / "model.pt")
    run_info["total_wall_sec"] = round(time.time() - t0, 1)
    write_json(out / "config.json", run_info)
    print(f"done in {run_info['total_wall_sec']:.0f}s -> {out}")


if __name__ == "__main__":
    sys.exit(main())
