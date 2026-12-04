"""벡터 환경 처리량 측정 → results/benchmark.md.

모드 (n_envs마다, 각각 --seconds초 측정):
  random : 무작위 유효 행동. 환경 + IPC만의 처리량.
  mlp    : 매 벡터 스텝마다 GPU MLP(256,256) 순전파 + 마스크 샘플링 (PPO 롤아웃 수집 흉내).
  dqn    : mlp + 에이전트 스텝 4개마다 Double DQN식 Adam 업데이트 1회(batch 256, CPU 리플레이에서 샘플).
--concurrent K: 같은 측정을 K개 프로세스로 동시에 돌려 "학습 K개 동시 실행" 상황의 run당 처리량을 잰다.

사용: uv run python scripts/benchmark_env.py --n-envs 1 4 8 12 --concurrent 3 4 --concurrent-n-envs 4 8
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tftrl.vec_env import make_vec_env

MODES = ("random", "mlp", "dqn")
CONCLUSION_HEADER = "## 결론"


def bench_one(n_envs: int, seconds: float, warmup: int, seed: int) -> dict:
    import torch
    from torch import nn

    from tftrl.actions import ACTION_DIM
    from tftrl.env import OBS_DIM

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def mlp():
        return nn.Sequential(nn.Linear(OBS_DIM, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                             nn.Linear(256, ACTION_DIM)).to(dev)

    net, target = mlp(), mlp()
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    rng = np.random.default_rng(seed)
    buf_n = 50_000  # 리플레이 샘플링 + 전송 비용을 흉내 내는 CPU 버퍼 (내용은 무작위)
    buf_obs = rng.random((buf_n, OBS_DIM), dtype=np.float32)
    buf_mask = rng.random((buf_n, ACTION_DIM)) < 0.5
    buf_mask[:, 0] = True

    def act_random(obs, masks):
        scores = rng.random(masks.shape)
        scores[~masks] = -1.0
        return scores.argmax(axis=1)

    @torch.no_grad()
    def act_mlp(obs, masks):
        logits = net(torch.from_numpy(obs).to(dev))
        logits = logits.masked_fill(~torch.from_numpy(masks).to(dev), -1e9)
        return torch.distributions.Categorical(logits=logits).sample().cpu().numpy()

    def dqn_update():
        idx = rng.integers(0, buf_n, 256)
        nidx = (idx + 1) % buf_n
        s = torch.from_numpy(buf_obs[idx]).to(dev)
        s2 = torch.from_numpy(buf_obs[nidx]).to(dev)
        m2 = torch.from_numpy(buf_mask[nidx]).to(dev)
        a = torch.from_numpy(rng.integers(0, ACTION_DIM, 256)).to(dev)
        r = torch.from_numpy(rng.random(256, dtype=np.float32)).to(dev)
        with torch.no_grad():
            a2 = net(s2).masked_fill(~m2, -1e9).argmax(1, keepdim=True)
            y = r + 0.995 * target(s2).gather(1, a2).squeeze(1)
        q = net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(q, y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()

    out = {"n_envs": n_envs, "impl": "Dummy" if n_envs == 1 else "Subproc", "device": str(dev)}
    venv = make_vec_env(n_envs, {}, base_seed=seed)
    try:
        obs, masks = venv.reset()
        for mode in MODES:
            act = act_random if mode == "random" else act_mlp
            pending = 0
            for _ in range(warmup):
                obs, masks, _, _, _ = venv.step(act(obs, masks))
            if dev.type == "cuda":
                torch.cuda.synchronize()
            steps = eps = 0
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < seconds:
                obs, masks, _, dones, _ = venv.step(act(obs, masks))
                steps += n_envs
                eps += int(dones.sum())
                if mode == "dqn":
                    pending += n_envs
                    while pending >= 4:
                        dqn_update()
                        pending -= 4
            if dev.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            out[mode] = steps / elapsed
            out[mode + "_eps"] = eps / elapsed
    finally:
        venv.close()
    return out


def run_concurrent(k: int, n_envs: int, seconds: float, warmup: int) -> list[dict]:
    cmd = [sys.executable, __file__, "--worker", str(n_envs), "--seconds", str(seconds), "--warmup", str(warmup)]
    procs = [subprocess.Popen(cmd + ["--seed", str(1000 * (j + 1))], stdout=subprocess.PIPE, text=True)
             for j in range(k)]
    results = []
    for p in procs:
        stdout, _ = p.communicate()
        if p.returncode != 0:
            raise RuntimeError(f"concurrent worker failed (exit {p.returncode})")
        results.append(json.loads(stdout.strip().splitlines()[-1]))
    return results


def fmt(x: float) -> str:
    return f"{x:,.0f}"


def render(single: list[dict], conc: list[tuple[int, int, list[dict]]], args, gpu: str) -> str:
    lines = [
        "# 환경 처리량 벤치마크",
        "",
        f"`uv run python scripts/benchmark_env.py --n-envs {' '.join(map(str, args.n_envs))}"
        + (f" --concurrent {' '.join(map(str, args.concurrent))} --concurrent-n-envs "
           f"{' '.join(map(str, args.concurrent_n_envs))}" if args.concurrent else "")
        + f" --seconds {args.seconds:g}`",
        "",
        f"- 측정일 {time.strftime('%Y-%m-%d %H:%M')}, {platform.system()} {platform.release()}, "
        f"Python {platform.python_version()}, 논리 코어 {os.cpu_count()}, GPU {gpu}",
        f"- 각 칸 = {args.seconds:g}초 측정의 초당 **에이전트 스텝** (벡터 스텝 × n_envs). 워밍업 {args.warmup} 벡터 스텝 제외.",
        "- random: 무작위 유효 행동 / mlp: + 매 스텝 GPU MLP(256,256) 순전파·마스크 샘플링 (PPO 롤아웃 수집 흉내) / "
        "dqn: mlp + 에이전트 4스텝마다 Adam 업데이트 1회 (batch 256, Double DQN 타깃).",
        "- n_envs=1은 `DummyVecEnv`(in-process), 나머지는 `SubprocVecEnv`(spawn, env당 프로세스 1개).",
        "",
        "## 단독 실행",
        "",
        "| n_envs | 구현 | random | mlp | dqn | 에피소드/초 (random) | 15분 스텝 (mlp) | 15분 스텝 (dqn) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in single:
        lines.append(f"| {r['n_envs']} | {r['impl']} | {fmt(r['random'])} | {fmt(r['mlp'])} | {fmt(r['dqn'])} | "
                     f"{r['random_eps']:.1f} | {r['mlp'] * 900 / 1e6:.2f}M | {r['dqn'] * 900 / 1e6:.2f}M |")
    if conc:
        lines += [
            "",
            "## 동시 실행 (K개 학습을 동시에 돌리는 상황)",
            "",
            "run당 값 = K개 프로세스의 최솟값 / 평균. 합계 = K개 합.",
            "",
            "| K | n_envs/run | random (min / 평균) | mlp (min / 평균) | dqn (min / 평균) | mlp 합계 | 15분 스텝/run (mlp min) | 15분 스텝/run (dqn min) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, n, rs in conc:
            cell = {m: (min(r[m] for r in rs), sum(r[m] for r in rs) / k) for m in MODES}
            lines.append(
                f"| {k} | {n} | " + " | ".join(f"{fmt(cell[m][0])} / {fmt(cell[m][1])}" for m in MODES)
                + f" | {fmt(sum(r['mlp'] for r in rs))} | {cell['mlp'][0] * 900 / 1e6:.2f}M | "
                  f"{cell['dqn'][0] * 900 / 1e6:.2f}M |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, nargs="+", default=[1, 4, 8, 12])
    ap.add_argument("--concurrent", type=int, nargs="*", default=[])
    ap.add_argument("--concurrent-n-envs", type=int, nargs="+", default=[4])
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/benchmark.md")
    ap.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)  # 동시 실행용 내부 모드
    args = ap.parse_args()

    if args.worker is not None:
        print(json.dumps(bench_one(args.worker, args.seconds, args.warmup, args.seed)))
        return

    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "없음(CPU)"

    single = []
    for n in args.n_envs:
        r = bench_one(n, args.seconds, args.warmup, args.seed)
        print(f"n_envs={n:>2} {r['impl']:<7} " + "  ".join(f"{m}={fmt(r[m])}/s" for m in MODES), flush=True)
        single.append(r)
    conc = []
    for k in args.concurrent:
        for n in args.concurrent_n_envs:
            rs = run_concurrent(k, n, args.seconds, args.warmup)
            print(f"K={k} n_envs={n:>2} per-run min " + "  ".join(f"{m}={fmt(min(r[m] for r in rs))}/s" for m in MODES),
                  flush=True)
            conc.append((k, n, rs))

    text = render(single, conc, args, gpu)
    out = Path(args.out)
    if out.exists():  # 손으로 쓴 결론 절은 다시 측정해도 보존
        old = out.read_text(encoding="utf-8")
        if CONCLUSION_HEADER in old:
            text += "\n" + old[old.index(CONCLUSION_HEADER):]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
