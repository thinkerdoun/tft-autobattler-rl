"""수정 A4–A5: 관측 개입(정책 민감도) 실험 + 적응형 휴리스틱 봇 기준선. 학습은 하지 않는다.

    uv run python scripts/intervene.py                    # → results/intervention.md, figures/fig_intervention.png
    uv run python scripts/intervene.py --rerun-adaptive   # 적응형 봇 1000판 평가 CSV를 다시 만든다

A4 개입: main DQN·PPO 5시드 각각이 기본 로비에서 직접 둔 판(seed 12345부터 --states-games판, greedy)에서
스테이지 ≥2 라운드 결정 시점의 관측을 모은다. 관측의 한 요소만 바꿔(환경 상태는 그대로) 정책 출력이 어떻게 바뀌는지 잰다.
인덱스는 모두 `env.OBS_SLICES`에서 얻는다.
  helper_add / helper_remove: 보유 증강의 리롤 도우미 칸 켜기(골드 등급 값) / 끄기 → 리롤 라인 선택
  mats_swap: 재료 AD↔AP 개수 맞바꾸기(AD ≠ AP인 상태) → 재료가 많아진 쪽 캐리 선택(부호를 맞춘 AP 선택 변화)
  contention_plus2: 원래 greedy 라인의 경합 +2명(다른 라인에서 옮겨 와 다른 플레이어 총수는 유지) → 그 라인 선택
  contention_minus2: 거울 개입(그 라인 −2명) → 그 라인의 Q 차이·확률 (greedy는 이미 100%)
  control_mokdon: (대조) 목돈 칸 켜기 → 리롤 라인 선택 (작아야 함)
지표: greedy 선택 비율 변화(두 알고리즘 공통), PPO는 정책 확률 질량 변화, DQN은 Q값 차이(목표 라인 쪽 최대 Q − 나머지 최대 Q) 변화.
시드 안 CI는 판 단위(같은 판의 상태를 판 평균으로 묶음), 시드 간 CI는 시드 5개 t-분포.

A5: AdaptiveBot(bots.py)을 기본 로비 0번 자리에 두고 1000판(--seed 12345, 판 g의 시드 = seed + g)을 평가해
results/eval/bot_adaptive{.csv,_decisions.csv,__contention.csv}를 쓰고, 같은 판의 main DQN 5시드와 짝지어 비교한다.
evaluate.py의 `bot:<name>`은 봇에 로비를 넘기지 않으므로(AdaptiveBot은 경합 계산에 로비가 필요) 여기서 평가 루프
(evaluate.play_games)와 경합 기록(eval_contention의 래퍼)을 재사용한다.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_contention as ec  # noqa: E402
import evaluate as ev  # noqa: E402
from tftrl.actions import ACTION_DIM, Phase, decode_round  # noqa: E402
from tftrl.augments import AUGMENT_BY_NAME, tier_mult  # noqa: E402
from tftrl.bots import AdaptiveBot  # noqa: E402
from tftrl.env import OBS_SLICES  # noqa: E402
from tftrl.items import Component  # noqa: E402
from tftrl.lobby import Lobby  # noqa: E402
from tftrl.logging_utils import CSVLogger  # noqa: E402
from tftrl.player import N_LINES  # noqa: E402
from tftrl.stats import mean_ci  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ALGOS = ["dqn", "ppo"]
SEEDS = [0, 1, 2, 3, 4]
ALGO_KO = {"dqn": "DQN", "ppo": "PPO"}
ALGO_COLOR = {"dqn": "#257de0", "ppo": "#f47230"}  # analyze.py와 같은 색
LINE_KO = ["리롤 AD", "리롤 AP", "4코 AD", "4코 AP", "고밸류 AD", "고밸류 AP"]

LINE_OF = np.array([decode_round(a).line for a in range(ACTION_DIM)])  # 라운드 행동 → 라인 0..5
GOLD_TIER = tier_mult(1)
HELPER = OBS_SLICES["augments_held"].start + AUGMENT_BY_NAME["리롤 도우미"].id
MOKDON = OBS_SLICES["augments_held"].start + AUGMENT_BY_NAME["목돈"].id
COMP_AD = OBS_SLICES["components"].start + Component.AD.value
COMP_AP = OBS_SLICES["components"].start + Component.AP.value
CONT = OBS_SLICES["line_contention"]

MIN_GAMES = 20  # 시드 간 요약에 넣을 최소 판 수 (analyze.py MIN_EVENT_GAMES와 같은 값). 그보다 적으면 판 단위 CI가 무의미
# (키, 표 이름, 기대 방향 설명, 지표 종류)
INTERVENTIONS = [
    ("helper_add", "리롤 도우미 추가", "리롤 라인 ↑", "reroll"),
    ("helper_remove", "리롤 도우미 제거", "리롤 라인 ↓", "reroll"),
    ("mats_swap", "재료 AD↔AP 교환", "많아진 쪽 캐리 ↑", "dmg"),
    ("contention_plus2", "그 라인 경합 +2명", "그 라인 ↓", "line"),
    ("contention_minus2", "그 라인 경합 −2명", "그 라인 Q 차이·확률 ↑ (greedy는 이미 100%)", "line"),
    ("control_mokdon", "(대조) 목돈 추가", "≈ 0", "reroll"),
]


# ------------------------------------------------------------------ A4: 상태 수집
def collect_states(agent, n_games: int, seed: int, batch: int = 32) -> dict:
    """정책이 직접 둔 판에서 스테이지 ≥2 라운드 결정의 (관측, 마스크, 판 번호)를 모은다(greedy, evaluate.py와 같은 판)."""
    obs_l, mask_l, game_l = [], [], []
    base = ev.agent_policy(agent)
    counter = iter(range(10**9))

    def act(envs, obs, masks):
        for env, o, m in zip(envs, obs, masks):
            if env._decision[0] == Phase.ROUND and env.lobby.stage >= 2:
                if not hasattr(env.lobby, "_iv_game"):
                    env.lobby._iv_game = next(counter)
                obs_l.append(o.copy()); mask_l.append(m.copy()); game_l.append(env.lobby._iv_game)
        return base(envs, obs, masks)

    ev.play_games(act, n_games, seed, {"lobby": "default"}, batch=batch, keep_decisions=False)
    return {"obs": np.stack(obs_l), "mask": np.stack(mask_l), "game": np.array(game_l)}


# ------------------------------------------------------------------ A4: 관측 조작 (OBS_SLICES만 사용)
def helper_add(obs):
    sel = obs[:, HELPER] == 0
    out = obs.copy(); out[:, HELPER] = GOLD_TIER
    return sel, out


def helper_remove(obs):
    sel = obs[:, HELPER] > 0
    out = obs.copy(); out[:, HELPER] = 0.0
    return sel, out


def control_mokdon(obs):
    sel = obs[:, MOKDON] == 0
    out = obs.copy(); out[:, MOKDON] = GOLD_TIER
    return sel, out


def mats_swap(obs):
    """재료 AD·AP 칸을 맞바꾼다. 반환 sign: 교환 후 AP가 많아지면 +1, AD가 많아지면 −1."""
    sel = obs[:, COMP_AD] != obs[:, COMP_AP]
    out = obs.copy()
    out[:, COMP_AD], out[:, COMP_AP] = obs[:, COMP_AP], obs[:, COMP_AD]
    return sel, out, np.sign(obs[:, COMP_AD] - obs[:, COMP_AP])


def contention_plus2(obs, target, k: int = 2):
    """target 라인(상태별 0..5)의 경합을 k명 늘린다. 다른 라인 중 가장 붐비는 곳에서 한 명씩 옮겨
    다른 플레이어 총수(관측 alive와의 일관성)를 유지한다. 옮길 사람이 k명 없으면 그 상태는 제외."""
    unit = 1.0 / 7
    counts = np.rint(obs[:, CONT] / unit).astype(int)
    out = obs.copy()
    sel = np.zeros(len(obs), dtype=bool)
    for i, t in enumerate(target):
        c = counts[i].copy()
        if c.sum() - c[t] < k:
            continue
        for _ in range(k):
            others = [j for j in range(N_LINES) if j != t]
            j = max(others, key=lambda x: c[x])
            c[j] -= 1; c[t] += 1
        out[i, CONT] = c * unit
        sel[i] = True
    return sel, out


def contention_minus2(obs, target, k: int = 2):
    """contention_plus2의 거울: target 라인의 경합을 k명 줄이고 가장 덜 붐비는 다른 라인으로 한 명씩 옮긴다.
    target 라인에 k명 이상 없으면 제외. greedy 목표 선택은 이미 100%라 Q 차이·확률로만 본다."""
    unit = 1.0 / 7
    counts = np.rint(obs[:, CONT] / unit).astype(int)
    out = obs.copy()
    sel = np.zeros(len(obs), dtype=bool)
    for i, t in enumerate(target):
        c = counts[i].copy()
        if c[t] < k:
            continue
        for _ in range(k):
            others = [j for j in range(N_LINES) if j != t]
            j = min(others, key=lambda x: c[x])
            c[j] += 1; c[t] -= 1
        out[i, CONT] = c * unit
        sel[i] = True
    return sel, out


# ------------------------------------------------------------------ A4: 정책 출력
def policy_outputs(agent, obs, mask):
    """반환: (greedy 행동, 행동 확률(PPO) 또는 None, 마스크 적용 Q(DQN) 또는 None)."""
    import torch
    from tftrl.agents.networks import masked_logits
    x = torch.as_tensor(obs, dtype=torch.float32, device=agent.device)
    m = torch.as_tensor(mask, device=agent.device)
    with torch.no_grad():
        if hasattr(agent, "net"):
            logits = masked_logits(agent.net(x)[0], m)
            probs = torch.softmax(logits, 1).cpu().numpy()
            return probs.argmax(1), probs, None
        q = masked_logits(agent.online(x), m).cpu().numpy()
        return q.argmax(1), None, q


def target_score(greedy, probs, q, in_target, mask):
    """in_target: bool[n, 96] 목표 행동 집합. 반환 (greedy가 목표 안인지, 목표 확률 질량, 유효 행동 중 Q 차이)."""
    hit = in_target[np.arange(len(greedy)), greedy].astype(float)
    mass = None if probs is None else (probs * in_target).sum(1)
    gap = None
    if q is not None:
        valid = np.asarray(mask, dtype=bool)
        qa = np.where(in_target & valid, q, -np.inf).max(1)
        qb = np.where(~in_target & valid, q, -np.inf).max(1)
        gap = qa - qb
    return hit, mass, gap


def run_interventions(agent, states: dict) -> list[dict]:
    obs, mask, game = states["obs"], states["mask"], states["game"]
    g0, p0, q0 = policy_outputs(agent, obs, mask)
    line0 = LINE_OF[g0]
    reroll_set = np.broadcast_to(LINE_OF // 2 == 0, (len(obs), ACTION_DIM))
    ap_set = np.broadcast_to(LINE_OF % 2 == 1, (len(obs), ACTION_DIM))
    line0_set = LINE_OF[None, :] == line0[:, None]
    out = []
    for key, *_ in INTERVENTIONS:
        sign = np.ones(len(obs))
        if key == "mats_swap":
            sel, obs1, sign = mats_swap(obs)
            tset = ap_set
        elif key in ("contention_plus2", "contention_minus2"):
            sel, obs1 = (contention_plus2 if key == "contention_plus2" else contention_minus2)(obs, line0)
            tset = line0_set
        else:
            sel, obs1 = {"helper_add": helper_add, "helper_remove": helper_remove,
                         "control_mokdon": control_mokdon}[key](obs)
            tset = reroll_set
        g1, p1, q1 = policy_outputs(agent, obs1, mask)
        h0, m0, d0 = target_score(g0, p0, q0, tset, mask)
        h1, m1, d1 = target_score(g1, p1, q1, tset, mask)
        row = {"key": key, "sel": sel, "game": game, "sign": sign, "d_hit": sign * (h1 - h0),
               "changed": (LINE_OF[g1] != line0).astype(float), "base_hit": h0}
        row["d_mass"] = None if m0 is None else sign * (m1 - m0)
        row["d_gap"] = None if d0 is None else sign * (d1 - d0)
        row["base_gap_abs"] = None if d0 is None else np.abs(d0)
        # 원래 greedy 라인 기준(부호 없음): 어떤 개입이든 argmax 라인의 우위는 평균적으로 줄어드는 경향이 있어 경합 결과의 대조로 쓴다
        _, m0l, d0l = target_score(g0, p0, q0, line0_set, mask)
        _, m1l, d1l = target_score(g1, p1, q1, line0_set, mask)
        row["d_mass0"] = None if m0l is None else m1l - m0l
        row["d_gap0"] = None if d0l is None else d1l - d0l
        out.append(row)
    return out


def clustered(values, games) -> tuple[float, float, int]:
    """판 단위로 평균을 낸 뒤 판들에 대한 평균 ± 95% CI. 반환 (평균, 반폭, 판 수)."""
    if len(values) == 0:
        return float("nan"), float("nan"), 0
    per_game = pd.Series(values).groupby(np.asarray(games)).mean().to_numpy()
    m, h = mean_ci(per_game)
    return m, h, len(per_game)


def summarize_run(algo: str, seed: int, rows: list[dict]) -> list[dict]:
    recs = []
    for r in rows:
        s = r["sel"]
        rec = {"algo": algo, "seed": seed, "key": r["key"], "n_states": int(s.sum())}
        for name in ("d_hit", "changed", "base_hit", "d_mass", "d_gap", "base_gap_abs", "d_mass0", "d_gap0"):
            if r[name] is None:
                continue
            m, h, ng = clustered(r[name][s], r["game"][s])
            rec[name], rec[name + "_half"] = m, h
            rec["n_games"] = ng
        recs.append(rec)
    return recs


def run_a4(n_games: int, seed: int) -> pd.DataFrame:
    recs = []
    for algo in ALGOS:
        for s in SEEDS:
            path = ROOT / f"runs/main_{algo}_s{s}_ranker/model.pt"
            t0 = time.time()
            agent = ev.load_agent(path, "cpu")
            states = collect_states(agent, n_games, seed)
            recs += summarize_run(algo, s, run_interventions(agent, states))
            print(f"  {algo} s{s}: {len(states['obs'])} states from {n_games} games ({time.time() - t0:.0f}s)")
    return pd.DataFrame(recs)


# ------------------------------------------------------------------ A5: 적응형 봇 평가
class Rv2AdaptiveBot(AdaptiveBot):
    """비교용 변형(커밋된 봇 규칙은 바꾸지 않음): 검토 rv2의 200판 스크래치 규칙처럼 리롤 도우미 → 리롤, 그 외 4코.
    리롤 뭉치·이자 확장·큰 그림 규칙만 뺀다. 결과는 메모리에서만 쓰고 CSV로 남기지 않는다."""
    REROLL_AUGS = frozenset({"리롤 도우미"})
    HIGHVALUE_AUGS = frozenset()


def adaptive_policy(bot=None):
    bot = AdaptiveBot() if bot is None else bot

    def act(envs, obs, masks):
        out = []
        for env, m in zip(envs, masks):
            bot.lobby = env.lobby  # 경합 계산용 (관측 line_contention과 같은 정보)
            out.append(bot.act(env._decision[0], env.agent, env._decision[1], m, env.lobby.rng))
        return out
    return act


def run_adaptive(games: int, seed: int, out_dir: Path) -> None:
    """evaluate.py와 같은 판 집합으로 평가. 경합 기록 래퍼를 켠 채 한 번만 돌린다(기록만 추가, 등수 불변)."""
    Lobby.apply_agent_action, ev.game_row = ec._apply, ec._row
    try:
        rows, decisions = ev.play_games(adaptive_policy(), games, seed, {"lobby": "default"}, batch=32)
    finally:
        Lobby.apply_agent_action, ev.game_row = ec._orig_apply, ec._orig_row
    out = out_dir / "bot_adaptive.csv"
    with CSVLogger(out, ev.GAME_FIELDS) as w:
        for r in rows:
            w.log({k: r[k] for k in ev.GAME_FIELDS})
    with CSVLogger(out_dir / "bot_adaptive_decisions.csv", ev.DECISION_FIELDS) as w:
        for r in decisions:
            w.log(r)
    with CSVLogger(out_dir / "bot_adaptive__contention.csv", ec.FIELDS) as w:
        for r in rows:
            w.log({k: r[k] for k in ec.FIELDS})
    s = ev.summarize(rows)
    print(f"bot:adaptive on default: {games} games, mean placement {s['mean_placement']:.3f} -> {out}")


def paired_vs_dqn(eval_dir: Path, ad: pd.DataFrame) -> pd.DataFrame:
    """같은 판(game)끼리 짝지어 적응형 봇 등수 − DQN 등수. 시드별 판 단위 CI. ad: game, placement 열."""
    ad = ad[["game", "placement"]]
    recs = []
    for s in SEEDS:
        dq = pd.read_csv(eval_dir / f"main_dqn_s{s}_ranker.csv")[["game", "placement"]]
        m = ad.merge(dq, on="game", suffixes=("_ad", "_dqn"))
        d = (m.placement_ad - m.placement_dqn).to_numpy()
        mean, half = mean_ci(d)
        recs.append({"seed": s, "n": len(m), "dqn": m.placement_dqn.mean(), "adaptive": m.placement_ad.mean(),
                     "diff": mean, "half": half, "adaptive_better": float((d < 0).mean()),
                     "dqn_better": float((d > 0).mean())})
    return pd.DataFrame(recs)


# ------------------------------------------------------------------ 보고서
def fmt_ci(m, h, pct=True, digits=1):
    if m is None or pd.isna(m):
        return "—"
    k = 100 if pct else 1
    return f"{m * k:+.{digits}f} ± {h * k:.{digits}f}"


def verdict(lo, hi) -> str:
    return "0보다 크다" if lo > 0 else "0보다 작다" if hi < 0 else "0과 구별되지 않는다"


def seed_consistency(vals: pd.Series, halves: pd.Series) -> str:
    pos, neg = int((vals > 0).sum()), int((vals < 0).sum())
    sig_pos = int(((vals - halves) > 0).sum())
    sig_neg = int(((vals + halves) < 0).sum())
    return f"+{pos}/−{neg} (CI 밖: +{sig_pos}/−{sig_neg})"


def a4_tables(df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    lines, across = [], []
    for key, name, expect, kind in INTERVENTIONS:
        lines.append(f"\n#### {name} (기대: {expect})\n")
        hdr = ("| 정책 | 시드 | 상태 수 (판) | 개입 전 목표 선택 | greedy 목표 선택 변화 (%p) | PPO 확률 질량 변화 (%p) | "
               "DQN Q값 차이 변화 (기준: 개입 전 Q 차이 절댓값 평균) | greedy 라인 바뀜 |")
        lines += [hdr, "|" + "---|" * 8]
        for algo in ALGOS:
            sub = df[(df.key == key) & (df.algo == algo)].sort_values("seed")
            for _, r in sub.iterrows():
                if r.n_states == 0:
                    lines.append(f"| {ALGO_KO[algo]} | s{r.seed} | 0 | — | — | — | — | — |")
                    continue
                star = "" if r.n_games >= MIN_GAMES else " *"
                lines.append(
                    f"| {ALGO_KO[algo]} | s{r.seed}{star} | {r.n_states} ({int(r.n_games)}) | {100 * r.base_hit:.1f}% | "
                    f"{fmt_ci(r.d_hit, r.d_hit_half)} | "
                    f"{fmt_ci(r.get('d_mass'), r.get('d_mass_half')) if algo == 'ppo' else '—'} | "
                    f"{fmt_ci(r.get('d_gap'), r.get('d_gap_half'), pct=False, digits=3) + f' (기준 {r.base_gap_abs:.3f})' if algo == 'dqn' else '—'} | "
                    f"{100 * r.changed:.1f}% |")
            ok = sub[sub.n_games >= MIN_GAMES]
            if len(ok) == 0:
                continue
            m, h = mean_ci(ok.d_hit)
            mc, hc = mean_ci(ok.changed)
            rec = {"key": key, "name": name, "algo": algo, "n_seeds": len(ok), "d_hit": m, "d_hit_half": h,
                   "consistency": seed_consistency(ok.d_hit, ok.d_hit_half), "changed": mc, "changed_half": hc}
            extra = "d_mass" if algo == "ppo" else "d_gap"
            if extra in ok and ok[extra].notna().all():
                rec[extra], rec[extra + "_half"] = mean_ci(ok[extra])
                rec["extra_consistency"] = seed_consistency(ok[extra], ok[extra + "_half"])
            extra0 = extra + "0"
            if extra0 in ok and ok[extra0].notna().all():
                rec["l0"], rec["l0_half"] = mean_ci(ok[extra0])
                rec["l0_consistency"] = seed_consistency(ok[extra0], ok[extra0 + "_half"])
            across.append(rec)
        sub = df[df.key == key]
        if ((sub.n_states == 0) | ~(sub.n_games >= MIN_GAMES)).any():
            lines.append(f"\n\\* 판 {MIN_GAMES}개 미만 시드(0 포함): 판 단위 CI가 무의미해 시드 간 요약과 그림에서 뺐다.")
    return "\n".join(lines) + "\n", pd.DataFrame(across)


def a4_line0_table(across: pd.DataFrame) -> str:
    """원래 greedy 라인 기준(부호 없음) 지표: 경합 개입과 무관한 개입을 같은 잣대로 비교한다."""
    out = ["| 개입 | 정책 | 원래 greedy 라인의 Q 차이(DQN) / 확률(PPO, %p) 변화 | 시드 일관성 | greedy 라인 바뀜 |",
           "|" + "---|" * 5]
    for _, r in across.iterrows():
        if pd.isna(r.get("l0")):
            continue
        val = (fmt_ci(r.l0, r.l0_half) + " %p") if r.algo == "ppo" else fmt_ci(r.l0, r.l0_half, pct=False, digits=3)
        out.append(f"| {r['name']} | {ALGO_KO[r.algo]} | {val} | {r.l0_consistency} | "
                   f"{fmt_ci(r.changed, r.changed_half).lstrip('+')}% |")
    return "\n".join(out) + "\n"


def a4_summary_table(across: pd.DataFrame) -> str:
    out = ["| 개입 | 정책 | 시드 | greedy 목표 선택 변화 (%p, 시드 CI) | 시드 부호 일관성 | 확률(PPO) / Q 차이(DQN) 변화 | 그 지표의 시드 일관성 | greedy 라인 바뀜 |",
           "|" + "---|" * 8]
    for _, r in across.iterrows():
        if r.algo == "ppo":
            extra = fmt_ci(r.get("d_mass"), r.get("d_mass_half")) + " %p"
        else:
            extra = fmt_ci(r.get("d_gap"), r.get("d_gap_half"), pct=False, digits=3)
        out.append(f"| {r['name']} | {ALGO_KO[r.algo]} | {r.n_seeds} | {fmt_ci(r.d_hit, r.d_hit_half)} "
                   f"({verdict(r.d_hit - r.d_hit_half, r.d_hit + r.d_hit_half)}) | {r.consistency} | {extra} | "
                   f"{r.get('extra_consistency', '—')} | {fmt_ci(r.changed, r.changed_half).lstrip('+')}% |")
    return "\n".join(out) + "\n"


def make_figure(df: pd.DataFrame, across: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if "Malgun Gothic" in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5, "axes.axisbelow": True,
                         "legend.frameon": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    for ax, col, title in [(axes[0], "d_hit", "목표 행동의 greedy 선택 변화 (부호: 기대 방향 표의 정의)"),
                           (axes[1], "changed", "greedy 라인(6개 중)이 바뀐 상태 비율")]:
        # 경합 -2는 greedy 목표 선택이 이미 100%라 왼쪽 지표가 의미 없음(표의 Q 차이·확률로 본다)
        items = [(k, n) for k, n, _, _ in INTERVENTIONS if not (col == "d_hit" and k == "contention_minus2")]
        x = np.arange(len(items))
        for j, algo in enumerate(ALGOS):
            off = (j - 0.5) * 0.32
            a = across[across.algo == algo].set_index("key")
            for i, (key, _n) in enumerate(items):
                if key not in a.index:
                    continue
                m, h = a.loc[key, col], a.loc[key, col + "_half"]
                lo = min(h, m) if col == "changed" else h  # 비율은 0 아래로 그리지 않음
                ax.bar(x[i] + off, 100 * m, 0.3, color=ALGO_COLOR[algo], alpha=0.85,
                       label=f"{ALGO_KO[algo]} 시드 평균 ± 95% CI" if i == 0 else None)
                ax.errorbar(x[i] + off, 100 * m, yerr=[[100 * lo], [100 * h]], color="#333333", capsize=3, lw=1)
                pts = df[(df.algo == algo) & (df.key == key) & (df.n_games >= MIN_GAMES)][col]
                ax.scatter(np.full(len(pts), x[i] + off), 100 * pts, s=14, color="#222222", edgecolor="white",
                           linewidths=0.5, zorder=4, label="시드별 값" if (i == 0 and j == 0) else None)
        ax.axhline(0, color="#8c8c8c", lw=0.8)
        if col == "changed":
            ctl = across[(across.algo == "dqn") & (across.key == "control_mokdon")]
            if len(ctl):
                ref = ax.axhline(100 * ctl.changed.iloc[0], color=ALGO_COLOR["dqn"], ls="--", lw=1,
                                 label="DQN 대조(목돈) 수준")
                ax.legend(handles=[ref], fontsize=8, loc="upper right")
        ax.set_xticks(x, [n.replace("−", "-") for _k, n in items], rotation=20, ha="right")
        ax.set_ylabel("%p" if col == "d_hit" else "%")
        ax.set_title(title, fontsize=10)
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("관측 개입 실험: 관측 한 요소만 바꿨을 때 main 정책의 선택 변화 (환경 상태는 그대로)", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def adaptive_section(eval_dir: Path, variant: pd.DataFrame) -> str:
    ad = pd.read_csv(eval_dir / "bot_adaptive.csv")
    p = ad.placement.to_numpy()
    m, h = mean_ci(p)
    m200, h200 = mean_ci(p[:200])
    lines = ["## 2. 적응형 휴리스틱 봇 기준선 (수정 A5)\n",
             "규칙(`src/tftrl/bots.py` `AdaptiveBot`, 이름 `adaptive`): 매 결정마다 라인을 다시 고른다. "
             "종류는 리롤 도우미/리롤 뭉치 보유 → 리롤, 이자 확장/큰 그림 보유 → 고밸류, 그 외 4코(앞 규칙 우선). "
             "캐리 유형은 AD/AP(딜템 1개 = 재료 2개) 차가 2 이상이면 많은 쪽, 아니면 그 종류의 AD·AP 중 경합(같은 라인을 쓰는 "
             "생존한 다른 플레이어 수)이 적은 쪽, 동률이면 공통 규칙(`carry_dmg`). 레벨·리롤·연패 운영은 고른 종류의 라인 봇 규칙을, "
             "증강·조합·회전초밥은 기본 라인 봇 규칙(전투 점수)을 쓴다. 검토 rv2가 200판에 쓴 스크래치 규칙(리롤 도우미 → 리롤, "
             "그 외 4코, 재료 차 ≥2 → 그쪽, 아니면 덜 붐비는 AD/AP)을 그대로 포함하고, 과제 지시대로 리롤 뭉치·이자 확장·큰 그림 "
             "규칙을 더했다. 기본 로비 0번 자리, 1000판(seed 12345–13344), 다른 7자리는 기존 봇 그대로.\n",
             "| 정책 | 평균 등수 (판 CI) | 4등 이내 | 1등 | 7·8등 |", "|---|---|---|---|---|",
             f"| 적응형 봇 (1000판) | {m:.3f} ± {h:.3f} | {100 * (p <= 4).mean():.1f}% | {100 * (p == 1).mean():.1f}% | "
             f"{100 * (p >= 7).mean():.1f}% |"]
    for name, label in [("fasthv", "빠른고밸류봇"), ("fourcost", "4코봇"), ("reroll", "리롤봇"), ("highvalue", "고밸류봇")]:
        f = eval_dir / f"bot_{name}.csv"
        if f.exists():
            q = pd.read_csv(f).placement.to_numpy()
            qm, qh = mean_ci(q)
            lines.append(f"| {label} (참고, 같은 판) | {qm:.3f} ± {qh:.3f} | {100 * (q <= 4).mean():.1f}% | "
                         f"{100 * (q == 1).mean():.1f}% | {100 * (q >= 7).mean():.1f}% |")
    lines.append(f"\n- 처음 200판(seed 12345–12544, rv2와 같은 판 집합): {m200:.3f} ± {h200:.3f} (rv2 스크래치 규칙 4.27 ± 0.28).")
    fl = ad.final_line.value_counts(normalize=True)
    fd = ad.final_dmg.value_counts(normalize=True)
    lines.append("- 최종 라인 종류: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in fl.items())
                 + " / 캐리 유형: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in fd.items()) + ".")

    pr = paired_vs_dqn(eval_dir, ad)
    lines += ["\n### 같은 판 짝지은 비교: 적응형 봇 − main DQN (등수 차이, 음수면 적응형 봇이 더 좋음)\n",
              "| DQN 시드 | 판 수 | DQN 평균 등수 | 적응형 봇 평균 등수 | 차이 (판 단위 95% CI) | 적응형이 더 좋은 판 | DQN이 더 좋은 판 |",
              "|---|---|---|---|---|---|---|"]
    for _, r in pr.iterrows():
        lines.append(f"| s{int(r.seed)} | {int(r.n)} | {r.dqn:.3f} | {r.adaptive:.3f} | {r['diff']:+.3f} ± {r.half:.3f} | "
                     f"{100 * r.adaptive_better:.1f}% | {100 * r.dqn_better:.1f}% |")
    dm, dh = mean_ci(pr["diff"])
    n_sig = int(((pr["diff"] - pr.half) > 0).sum())
    lines.append(f"\n- 시드 5개 평균 차이: **{dm:+.3f} ± {dh:.3f}등** (시드 t-CI, {verdict(dm - dh, dm + dh)}). "
                 f"판 단위 CI가 0보다 큰(DQN이 뚜렷이 나은) 시드: {n_sig}/5.")

    v = variant.placement.to_numpy()
    vm, vh = mean_ci(v)
    v200, vh200 = mean_ci(v[:200])
    pv = paired_vs_dqn(eval_dir, variant)
    pvm, pvh = mean_ci(pv["diff"])
    lines += ["\n### 비교용 변형: rv2 규칙만 (리롤 뭉치·이자 확장·큰 그림 규칙 제외)\n",
              "과제 규칙의 영향을 보려고 같은 1000판에서 한 번 더 돌렸다(`intervene.py` `Rv2AdaptiveBot`, CSV는 남기지 않음). "
              "리롤 도우미 → 리롤, 그 외 4코이고 나머지(캐리·경합·레벨·증강 선택)는 위와 같다.\n",
              f"- 평균 등수 {vm:.3f} ± {vh:.3f} (처음 200판 {v200:.3f} ± {vh200:.3f}; rv2 스크래치 4.27 ± 0.28), "
              f"4등 이내 {100 * (v <= 4).mean():.1f}%, 1등 {100 * (v == 1).mean():.1f}%, 7·8등 {100 * (v >= 7).mean():.1f}%.",
              "- main DQN 대비 같은 판 짝지은 차이(변형 − DQN): "
              + ", ".join(f"s{int(r.seed)} {r['diff']:+.3f} ± {r.half:.3f}" for _, r in pv.iterrows())
              + f" → 시드 평균 **{pvm:+.3f} ± {pvh:.3f}등** ({verdict(pvm - pvh, pvm + pvh)}), "
              f"판 단위 CI가 0보다 큰 시드 {int(((pv['diff'] - pv.half) > 0).sum())}/5.",
              f"- 두 규칙의 평균 등수 차이(과제 규칙 − 변형)는 {m - vm:+.3f}등이다."]
    return "\n".join(lines) + "\n"


MANUAL_START, MANUAL_END = "<!-- 수동 해석 시작 -->", "<!-- 수동 해석 끝 -->"


def write_report(df, across, args, out: Path, variant: pd.DataFrame) -> None:
    manual = ""
    if out.exists():
        old = out.read_text(encoding="utf-8")
        if MANUAL_START in old and MANUAL_END in old:
            manual = old[old.index(MANUAL_START):old.index(MANUAL_END) + len(MANUAL_END)] + "\n\n"
    tables, _ = a4_tables(df)
    text = [manual + "# 개입 실험과 적응형 휴리스틱 기준선 (수정 A4–A5)\n",
            "`scripts/intervene.py`가 생성한다(수동 해석 블록은 다시 돌려도 보존). 학습은 하지 않았다.\n",
            "## 1. 관측 개입 실험 (정책 민감도, 수정 A4)\n",
            "### 방법\n",
            f"- 대상: `runs/main_{{dqn,ppo}}_s{{0..4}}_ranker/model.pt` 10개. 각 정책이 기본 로비에서 직접 둔 {args.states_games}판"
            f"(seed {args.seed}–{args.seed + args.states_games - 1}, greedy, `evaluate.py`와 같은 판)에서 스테이지 ≥2의 "
            "라운드 결정 시점 관측을 모두 모았다.",
            "- 각 상태에서 관측 벡터의 **한 요소만** 바꾸고(인덱스는 `env.OBS_SLICES`), 같은 마스크로 정책 출력을 다시 계산했다. "
            "환경 상태(실제 보유 증강·재료·다른 플레이어 라인)는 바꾸지 않았다. 즉 이것은 **정책 민감도** 실험이다. "
            "\"이 입력이 정책의 선택에 쓰이는가\"는 답하지만, \"실제로 그 증강을 가졌을 때 결과가 어떻게 되는가\"는 답하지 않는다.",
            "- 개입: 리롤 도우미 칸 켜기(골드 등급 값 "
            f"{GOLD_TIER:g}, 없던 상태) / 끄기(있던 상태), 재료 AD↔AP 개수 맞바꾸기(AD ≠ AP인 상태), 원래 greedy 라인의 경합 +2명"
            "(가장 붐비는 다른 라인에서 옮겨 다른 플레이어 총수 유지, 옮길 사람이 2명 없으면 제외)과 그 거울인 경합 −2명(그 라인에 2명 "
            "이상일 때, 가장 덜 붐비는 다른 라인으로 옮김), 대조로 목돈 칸 켜기(없던 상태).",
            "- 목표 행동: 리롤 도우미·목돈 → 리롤 라인(종류) 행동, 재료 교환 → AP 캐리 행동(부호를 맞춰 \"재료가 많아진 쪽\" 선택 변화로 "
            "보고: AD→AP로 바뀐 상태는 +, AP→AD는 −를 곱함), 경합 → 원래 greedy 라인 행동.",
            "- 지표: (1) greedy 선택이 목표 행동인 비율의 변화(DQN·PPO 공통, 평가에 쓰는 정책 그대로), (2) PPO: 목표 행동의 정책 "
            "확률 질량 변화, (3) DQN: Q값 차이(목표 행동 중 최대 Q − 나머지 유효 행동 중 최대 Q) 변화, (4) greedy 라인(6개 중)이 "
            "바뀐 상태 비율. 시드 안 CI는 판 단위(같은 판의 상태들을 판 평균으로 묶은 뒤 판들에 대한 95% CI), 시드 간 CI는 시드 값 "
            "5개의 t-분포 95% CI. 시드 일관성은 \"+양수 시드/−음수 시드 (판 단위 CI가 0을 벗어난 시드 수)\". "
            f"해당 상태가 판 {MIN_GAMES}개 미만에서만 나온 시드는 시드 간 요약에서 뺐다(analyze.py의 획득 판 20개 규칙과 같은 값; "
            "이 규칙은 첫 실행에서 DQN s1의 리롤 도우미 제거 상태가 1판뿐인 것을 본 뒤 정했다).",
            "\n### 요약 (시드 간)\n",
            a4_summary_table(across),
            "- 경합 −2명의 greedy 목표 선택 변화는 개입 전이 이미 100%라 음수(라인이 바뀐 비율)만 나올 수 있다. "
            "이 개입은 Q 차이·확률 열과 아래 대조 표로 읽는다.",
            "\n#### 대조: 원래 greedy 라인 기준 지표\n",
            "경합 개입의 목표는 \"원래 greedy 라인\"이라, 그 라인의 우위(Q 차이·확률)는 입력을 어떻게 바꾸든 평균적으로 줄어드는 "
            "경향이 있다(argmax로 고른 라인이므로). 그래서 모든 개입에 같은 잣대(원래 greedy 라인의 Q 차이·확률 변화, 부호 보정 없음)를 "
            "적용해 비교한다. 경합 +2가 정책이 경합을 쓰는 증거가 되려면 무관한 개입(목돈)보다 뚜렷이 커야 하고, 경합 −2는 반대 방향"
            "(양수)이어야 한다.\n",
            a4_line0_table(across),
            "![개입 실험](../figures/fig_intervention.png)\n",
            "\n### 시드별 결과\n",
            tables,
            "\n### 한계\n",
            "- **분포 밖 입력**: 바꾼 관측은 실제 게임에서 나오지 않는 조합일 수 있다(예: 리롤 도우미를 2-1 전에 보유, 재료를 바꿨는데 "
            "완성템·라인 진행도·캐리 별은 그대로, 경합을 옮겼는데 다른 플레이어 체력 순서는 그대로). 큰 변화나 무반응 모두 "
            "MLP의 외삽 특성일 수 있다.",
            "- **환경 수준 반사실이 아니다**: 실제로 그 증강을 강제했을 때의 등수·이후 결정(검토 rv1 Top 5 #2(b)의 env deepcopy 실험)은 "
            "하지 않았다. 효과 크기는 \"관측의 그 칸이 다음 한 결정에 주는 영향\"이고, 이후 상태가 바뀌며 누적되는 효과는 포함하지 않는다.",
            "- **상태 분포는 정책마다 다르다**: 각 정책이 직접 둔 판의 상태라서 시드끼리 같은 상태 집합이 아니다. 개입 전 목표 선택 비율이 "
            "이미 100% 또는 0%인 시드(PPO 고정 라인)는 한쪽 방향으로 바뀔 여지가 없다(천장·바닥 효과).",
            "- 개입 값의 선택(골드 등급 1개, +2명)은 하나뿐이다. 다른 크기에서의 반응 곡선은 보지 않았다.\n",
            adaptive_section(ROOT / "results/eval", variant),
            "\n### 한계 (적응형 봇)\n",
            "- 규칙은 사람이 한 번 짠 것이고 조정하지 않았다(검토 결과를 보고 고치지 않음). 더 잘 짠 규칙이 DQN을 따라잡을 가능성은 남는다.",
            "- 리롤 뭉치 → 리롤, 이자 확장·큰 그림 → 고밸류 규칙은 과제 지시를 따랐다. 검토 rv2는 이 환경에서 리롤 뭉치의 최적 대응이 "
            "4코라고 지적했고(밸런스 3.4a), 고밸류 라인은 이 환경에서 약하다(고밸류봇 약 6등). 그래서 이 두 규칙은 적응형 봇에 불리할 수 "
            "있다. 두 규칙을 뺀 변형의 결과를 위 \"비교용 변형\"에 함께 적었다. DQN과의 비교에는 더 강한 쪽을 기준선으로 읽는 것이 보수적이다.",
            "- 경합은 다른 플레이어의 현재 라인(관측 `line_contention`과 같은 정보)을 로비에서 직접 읽는다. 그래서 `evaluate.py "
            "--policy bot:adaptive`는 로비를 넘기지 않아 오류를 낸다. 이 평가는 `intervene.py`가 같은 평가 루프(`play_games`)로 돌렸다.",
            ]
    out.write_text("\n".join(text) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--states-games", type=int, default=500, help="정책당 상태 수집 판 수")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--adaptive-games", type=int, default=1000)
    ap.add_argument("--rerun-adaptive", action="store_true")
    ap.add_argument("--threads", type=int, default=2, help="torch CPU 스레드 (다른 작업과 CPU 공유)")
    ap.add_argument("--out", default=str(ROOT / "results/intervention.md"))
    args = ap.parse_args(argv)
    import torch
    torch.set_num_threads(args.threads)

    eval_dir = ROOT / "results/eval"
    if args.rerun_adaptive or not (eval_dir / "bot_adaptive.csv").exists():
        t0 = time.time()
        run_adaptive(args.adaptive_games, args.seed, eval_dir)
        print(f"adaptive eval {time.time() - t0:.0f}s")
    variant, _ = ev.play_games(adaptive_policy(Rv2AdaptiveBot()), args.adaptive_games, args.seed, {"lobby": "default"},
                               keep_decisions=False)
    variant = pd.DataFrame(variant)
    print(f"rv2-rule variant: mean placement {variant.placement.mean():.3f}")
    print("A4 interventions:")
    df = run_a4(args.states_games, args.seed)
    _, across = a4_tables(df)
    make_figure(df, across, ROOT / "figures/fig_intervention.png")
    write_report(df, across, args, Path(args.out), variant)
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
