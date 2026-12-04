"""본 실험 분석: 그림(figures/*.png), 표(figures/tab_*.md), 요약(results/summary.md) 생성 (plan Task 12).

    uv run python scripts/analyze.py [--runs runs] [--eval results/eval] [--out figures] [--summary results/summary.md]

입력 규칙 (Task 11 산출물):
- run 디렉터리 `runs/<run>/` (config.json, eval_curve.csv). 그룹 접두어(main, reward, lobby-gen, hp-min, hp-extra)가
  붙은 run만 쓴다. 알고리즘·시드·보상·학습 로비·하이퍼파라미터는 이름이 아니라 config.json에서 읽는다.
  config.json에 total_wall_sec가 없으면(학습 중) 건너뛴다.
- 평가 CSV: 기본 로비 `<eval>/<run>.csv`, 로비 변형 `<eval>/<run>__<lobby>.csv`, 봇 `<eval>/bot_<name>.csv`,
  결정 로그는 같은 이름 + `_decisions.csv` (열 정의는 scripts/evaluate.py docstring).
- 경합 기록(있으면): `<eval>/<run>__contention.csv`, `<eval>/bot_<name>__contention.csv` (scripts/eval_contention.py).

CI 규칙: 모든 수치는 평균 ± 95% CI (`tftrl.stats.mean_ci`). 한 조건에 run(시드)이 2개 이상이면 시드별 값의 CI,
run이 1개(봇, 시드 1개 조건)이면 판 단위 값의 CI. 데이터가 없는 그림은 건너뛰고 로그를 남긴다.
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from tftrl.items import RECIPE, Component  # noqa: E402
from tftrl.stats import mean_ci  # noqa: E402

GROUPS = ["main", "reward", "lobby-gen", "hp-min", "hp-extra"]
HP_FIELDS = {"ppo": ["lr", "ent_coef"], "dqn": ["lr", "eps_decay_frac"]}
HP_DEFAULT = {"ppo": {"lr": 3e-4, "ent_coef": 0.01}, "dqn": {"lr": 1e-4, "eps_decay_frac": 0.3}}
LOBBY_VARIANTS = ["reroll", "fourcost", "fasthv", "random"]
LOBBY_KO = {"default": "기본", "reroll": "리롤봇만", "fourcost": "4코봇만", "fasthv": "빠른고밸류봇만", "random": "랜덤 로비"}
LINES = ["reroll", "fourcost", "highvalue"]
LINE_KO = {"reroll": "리롤", "fourcost": "4코", "highvalue": "고밸류"}
BOTS = ["reroll", "fourcost", "highvalue", "fasthv", "random"]
BOT_KO = {"reroll": "리롤봇", "fourcost": "4코봇", "highvalue": "고밸류봇", "fasthv": "빠른고밸류봇", "random": "랜덤봇"}
ALGO_KO = {"dqn": "DQN", "ppo": "PPO"}
REWARD_KO = {"ranker": "랭커식(비대칭)", "symmetric": "대칭 LP", "ranker_centered": "랭커식-평균 제거"}
# 색: dataviz 기본 범주 팔레트 순서. 봇 색 = 그 봇의 라인 색 (라인·봇 일관), 랜덤봇은 회색.
ALGO_COLOR = {"dqn": "#257de0", "ppo": "#f47230"}
LINE_COLOR = {"reroll": "#00b894", "fourcost": "#f2a600", "highvalue": "#ee7fac"}
BOT_COLOR = {**LINE_COLOR, "fasthv": "#008a17", "random": "#8c8c8c"}
# 상위권 표준 레벨링 곡선 (spec §5.2)
STD_LEVEL = {(2, 1): 4, (2, 5): 5, (3, 2): 6, (3, 5): 7, (4, 1): 8, (4, 2): 8, (5, 1): 9, (5, 2): 9}
AUG_FLAGS = {"has_helper": "리롤 도우미", "has_bundle": "리롤 뭉치"}
ITEM_AD = {it.name: sum(c is Component.AD for c in rec) for it, rec in RECIPE.items()}
ITEM_AP = {it.name: sum(c is Component.AP for c in rec) for it, rec in RECIPE.items()}
MAT_BINS = ["AD≥2×AP", "AD>AP", "AD=AP", "AP>AD", "AP≥2×AD"]
DPI = 300


# ------------------------------------------------------------------ 통계·문장 도우미
def ci_table(df: pd.DataFrame, key: str, val: str, unit: str) -> pd.DataFrame:
    """df(열: run, game, key, val) → key별 평균·CI 반폭. unit='seed': run별 평균의 CI, 'game': 판별 평균의 CI."""
    lvl = ["run"] if unit == "seed" else ["run", "game"]
    per = df.groupby(lvl + [key], observed=True)[val].mean().reset_index()
    n_games = df[["run", "game", key]].drop_duplicates().groupby(key, observed=True).size()
    rows = []
    for k, g in per.groupby(key, observed=True, sort=True):
        vals = g[val].dropna().to_numpy()
        if len(vals) == 0:
            continue
        m, h = mean_ci(vals)
        rows.append({"key": k, "mean": m, "half": h, "n_units": len(vals), "n_games": int(n_games.get(k, 0))})
    return pd.DataFrame(rows, columns=["key", "mean", "half", "n_units", "n_games"]).set_index("key")


def ci_scalar(df: pd.DataFrame, val: str, unit: str) -> pd.Series:
    t = ci_table(df.assign(_k=0), "_k", val, unit)
    return t.iloc[0] if len(t) else pd.Series({"mean": np.nan, "half": np.nan, "n_units": 0, "n_games": 0})


def fmt(r, pct: bool = False) -> str:
    if r is None or pd.isna(r["mean"]):
        return "—"
    if r["n_units"] < 2:  # CI 없음
        return f"{100 * r['mean']:.1f}% (표본 1)" if pct else f"{r['mean']:.3f} (표본 1)"
    if pct:
        return f"{100 * r['mean']:.1f}% ± {100 * r['half']:.1f}%p"
    return f"{r['mean']:.3f} ± {r['half']:.3f}"


def compare(a, b, name_a: str, name_b: str, pct: bool = False) -> str:
    """두 추정치를 CI 겹침으로 비교한 문장 (과장 금지: 겹치면 '뚜렷하지 않다')."""
    if a is None or b is None or pd.isna(a["mean"]) or pd.isna(b["mean"]):
        return "비교할 데이터가 없다."
    head = f"{name_a} {fmt(a, pct)} vs {name_b} {fmt(b, pct)}"
    if min(a["n_units"], b["n_units"]) < 2:
        return f"{head} — 표본이 1개뿐이라 차이를 판단하지 않는다."
    if abs(a["mean"] - b["mean"]) <= a["half"] + b["half"]:
        return f"{head} — 95% CI가 겹쳐 차이가 뚜렷하지 않다."
    hi = name_a if a["mean"] > b["mean"] else name_b
    return f"{head} — CI가 겹치지 않는다({hi} 쪽이 더 높다)."


def sign_text(r, what: str, pct: bool = True) -> str:
    """차이 추정치 r이 0과 구별되는지."""
    if r is None or pd.isna(r["mean"]):
        return f"{what}: 데이터 없음."
    if r["n_units"] < 2:
        return f"{what} {fmt(r, pct)} (표본 1개, 판단 보류)."
    lo, hi = r["mean"] - r["half"], r["mean"] + r["half"]
    verdict = "0보다 크다" if lo > 0 else "0보다 작다" if hi < 0 else "0과 구별되지 않는다"
    return f"{what} {fmt(r, pct)} — CI가 {verdict}."


def sig_pos(r) -> bool:
    return r is not None and not pd.isna(r["mean"]) and r["n_units"] >= 2 and r["mean"] - r["half"] > 0


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def setup_style() -> None:
    names = {f.name for f in font_manager.fontManager.ttflist}
    if "Malgun Gothic" in names:
        plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams.update({
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 2, "legend.frameon": False, "figure.dpi": 100,
    })


def sr_label(sr) -> str:
    return f"{sr[0]}-{sr[1]}"


def count_mats(components, items) -> tuple[int, int]:
    ad = ap = 0
    if isinstance(components, str):
        for c in components.split(";"):
            ad += c == "AD"
            ap += c == "AP"
    if isinstance(items, str):
        for it in items.split(";"):
            ad += ITEM_AD.get(it, 0)
            ap += ITEM_AP.get(it, 0)
    return ad, ap


def mat_bin(ad: int, ap: int):
    if ad == 0 and ap == 0:
        return None
    if ad >= 2 * ap:
        return MAT_BINS[0]
    if ap >= 2 * ad:
        return MAT_BINS[4]
    return MAT_BINS[1] if ad > ap else MAT_BINS[3] if ap > ad else MAT_BINS[2]


# ------------------------------------------------------------------ 입력
@dataclass
class Ent:
    """비교 단위 (알고리즘 조건 또는 봇). games: 평가 CSV(run 열 추가)를 이은 것."""
    key: str
    label: str
    color: str
    runs: list[str]
    games: pd.DataFrame
    is_bot: bool = False
    _dec: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def unit(self) -> str:
        return "seed" if len(self.runs) >= 2 else "game"


class Analyzer:
    def __init__(self, runs_dir: Path, eval_dir: Path, out_dir: Path, summary: Path):
        self.runs_dir, self.eval_dir, self.out_dir, self.summary_path = runs_dir, eval_dir, out_dir, summary
        self.logs: list[str] = []
        self.sections: list[str] = []
        self.outputs: list[str] = []
        self._csv: dict[Path, pd.DataFrame | None] = {}
        self.runs = self.load_runs()

    def log(self, msg: str) -> None:
        print(f"[analyze] {msg}")
        self.logs.append(msg)

    def read(self, path: Path):
        if path not in self._csv:
            self._csv[path] = pd.read_csv(path) if path.exists() else None
        return self._csv[path]

    # ---- run 목록
    def load_runs(self) -> pd.DataFrame:
        rows = []
        for cfg_path in sorted(self.runs_dir.glob("*/config.json")):
            name = cfg_path.parent.name
            prefix = name.split("_")[0]
            if prefix not in GROUPS:
                continue
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if "total_wall_sec" not in cfg:
                self.log(f"{name}: 학습 미완료(config.json에 total_wall_sec 없음) → 제외")
                continue
            a, ac = cfg["args"], cfg["algo_config"]
            algo = a["algo"]
            row = {"run": name, "group": prefix, "algo": algo, "seed": int(a["seed"]), "reward": a["reward"],
                   "lobby": a["lobby"], "total_steps": int(a["total_steps"]), "lr": float(ac["lr"]),
                   "ent_coef": float(ac["ent_coef"]) if "ent_coef" in ac else np.nan,
                   "eps_decay_frac": float(ac["eps_decay_frac"]) if "eps_decay_frac" in ac else np.nan}
            row["hp_default"] = all(np.isclose(row[f], HP_DEFAULT[algo][f]) for f in HP_FIELDS[algo])
            row["is_main"] = row["hp_default"] and row["reward"] == "ranker" and row["lobby"] == "default"
            if (prefix == "main") != row["is_main"]:
                self.log(f"{name}: 접두어 '{prefix}'와 config 설정(main 조건={row['is_main']})이 다름 → config 기준으로 분류")
            rows.append(row)
        cols = ["run", "group", "algo", "seed", "reward", "lobby", "total_steps", "lr", "ent_coef",
                "eps_decay_frac", "hp_default", "is_main"]
        df = pd.DataFrame(rows, columns=cols)
        self.log(f"run {len(df)}개 사용: " + ", ".join(df.run))
        return df

    def select(self, algo=None, reward="ranker", lobby="default", vary=None) -> pd.DataFrame:
        """조건에 맞는 run. vary=하이퍼파라미터 이름이면 그 값만 자유, 나머지는 기본값."""
        r = self.runs
        if algo:
            r = r[r.algo == algo]
        if reward:
            r = r[r.reward == reward]
        if lobby:
            r = r[r.lobby == lobby]
        keep = []
        for _, row in r.iterrows():
            fixed = [f for f in HP_FIELDS[row.algo] if f != vary]
            keep.append(all(np.isclose(row[f], HP_DEFAULT[row.algo][f]) for f in fixed))
        return r[np.array(keep, dtype=bool)] if len(r) else r

    def eval_path(self, run: str, lobby: str = "default") -> Path:
        return self.eval_dir / (f"{run}.csv" if lobby == "default" else f"{run}__{lobby}.csv")

    def ent(self, key: str, label: str, color: str, runs, lobby: str = "default", is_bot: bool = False):
        """run 목록 → Ent (평가 CSV가 있는 run만). 하나도 없으면 None."""
        frames, used = [], []
        for run in runs:
            p = self.eval_dir / f"bot_{run}.csv" if is_bot else self.eval_path(run, lobby)
            g = self.read(p)
            if g is None:
                self.log(f"평가 CSV 없음: {p.name}")
                continue
            frames.append(g.assign(run=run))
            used.append(run)
        if not frames:
            return None
        return Ent(key, label, color, used, pd.concat(frames, ignore_index=True), is_bot)

    def agents(self) -> list[Ent]:
        out = []
        for algo in ["dqn", "ppo"]:
            e = self.ent(algo, ALGO_KO[algo], ALGO_COLOR[algo], list(self.select(algo).run))
            if e:
                out.append(e)
        return out

    def bots(self) -> list[Ent]:
        out = []
        for b in BOTS:
            if (self.eval_dir / f"bot_{b}.csv").exists():
                out.append(self.ent(f"bot_{b}", BOT_KO[b], BOT_COLOR[b], [b], is_bot=True))
        return out

    def decisions(self, e: Ent) -> pd.DataFrame:
        """ROUND 결정만, 결정 시점 보유 증강 플래그·재료 수·선택 지표를 붙여서 (캐시)."""
        if e._dec is not None:
            return e._dec
        frames = []
        for run in e.runs:
            p = self.eval_dir / f"bot_{run}_decisions.csv" if e.is_bot else \
                self.eval_path(run).with_name(f"{run}_decisions.csv")
            d = self.read(p)
            if d is None:
                self.log(f"결정 로그 없음: {p.name}")
                continue
            frames.append(d[d.phase == "ROUND"].assign(run=run))
        if not frames:
            e._dec = pd.DataFrame()
            return e._dec
        d = pd.concat(frames, ignore_index=True)
        names = d.augments.fillna("").map(lambda s: {x.rsplit(":", 1)[0] for x in s.split(";") if x})
        for col, aug in AUG_FLAGS.items():
            d[col] = names.map(lambda s, a=aug: a in s)
        mats = [count_mats(c, i) for c, i in zip(d.components, d["items"])]
        d["ad"] = [m[0] for m in mats]
        d["ap"] = [m[1] for m in mats]
        d["mat_bin"] = [mat_bin(a, b) for a, b in mats]
        d["is_reroll"] = (d.chosen_line == "reroll").astype(float)
        d["is_ap"] = (d.chosen_dmg == "AP").astype(float)
        d["allin"] = (d.roll_mode == 3).astype(float)
        d["pos"] = d.groupby(["run", "game"]).cumcount()
        e._dec = d
        return d

    # ---- 출력
    def save(self, fig, name: str) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.out_dir / name, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        self.outputs.append(name)

    def save_md(self, text: str, name: str) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / name).write_text(text, encoding="utf-8")
        self.outputs.append(name)

    def section(self, title: str, body: str) -> None:
        self.sections.append(f"## {title}\n\n{body.strip()}\n")

    def skip(self, what: str, why: str) -> None:
        self.log(f"건너뜀: {what} — {why}")


# ------------------------------------------------------------------ 공통 지표
def add_game_cols(g: pd.DataFrame) -> pd.DataFrame:
    return g.assign(top4=(g.placement <= 4).astype(float), win=(g.placement == 1).astype(float),
                    bot2=(g.placement >= 7).astype(float), used_loss=(g.n_loss_mode_rounds > 0).astype(float),
                    is_reroll=(g.final_line == "reroll").astype(float), is_ad=(g.final_dmg == "AD").astype(float),
                    line6=g.final_line + "-" + g.final_dmg)


MAIN_METRICS = [("placement", "평균 등수", False), ("top4", "4등 이내 비율", True),
                ("win", "1등 비율", True), ("bot2", "7·8등 비율", True)]


def ent_metric(e: Ent, val: str):
    return ci_scalar(add_game_cols(e.games), val, e.unit)


def bar_ci(ax, x, rows, color, width=0.8, label=None, pct=False):
    m = np.array([r["mean"] if r is not None else np.nan for r in rows], dtype=float)
    h = np.array([r["half"] if r is not None else 0 for r in rows], dtype=float)
    k = 100 if pct else 1
    ax.bar(x, m * k, width, yerr=h * k, color=color, label=label, capsize=3, edgecolor="white", linewidth=1,
           error_kw={"elinewidth": 1})


# ------------------------------------------------------------------ 1. 학습 곡선
def fig_learning_curves(A: Analyzer) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    lines, body = 0, []
    for algo in ["dqn", "ppo"]:
        runs = list(A.select(algo).run)
        curves = []
        for run in runs:
            p = A.runs_dir / run / "eval_curve.csv"
            if p.exists():
                curves.append(pd.read_csv(p)[["step", "mean_placement"]].assign(run=run))
        if not curves:
            continue
        c = pd.concat(curves)
        steps = sorted(set.intersection(*[set(x.step) for x in curves]))
        c = c[c.step.isin(steps)].assign(game=0)
        t = ci_table(c, "step", "mean_placement", "seed")
        x = t.index.to_numpy() / 1e6
        ax.plot(x, t["mean"], color=ALGO_COLOR[algo], label=f"{ALGO_KO[algo]} (시드 {len(curves)}개)", marker="o",
                markersize=4)
        ax.fill_between(x, t["mean"] - t["half"], t["mean"] + t["half"], color=ALGO_COLOR[algo], alpha=0.2, lw=0)
        last = t.iloc[-1]
        body.append(f"- {ALGO_KO[algo]}: 마지막 체크포인트({t.index[-1] / 1e6:.1f}M) 평균 등수 {fmt(last)} "
                    f"(시드 {len(curves)}개, 체크포인트마다 200판).")
        lines += 1
    if not lines:
        plt.close(fig)
        return A.skip("fig_learning_curves", "main 조건 run의 eval_curve.csv 없음")
    ax.axhline(4.5, color="#8c8c8c", ls="--", lw=1, label="로비 평균 (4.5)")
    ax.set_xlabel("학습 스텝 (백만)")
    ax.set_ylabel("평균 등수 (낮을수록 좋음)")
    ax.set_title("학습 곡선: 체크포인트 평가 평균 등수 (시드 평균 ± 95% CI)")
    ax.legend()
    A.save(fig, "fig_learning_curves.png")
    A.section("학습 곡선 (fig_learning_curves.png)", "\n".join(body))


# ------------------------------------------------------------------ 2. 메인 막대 + 표
def fig_main_bars(A: Analyzer, agents: list[Ent], bots: list[Ent]) -> None:
    ents = agents + bots
    if not agents:
        return A.skip("fig_main_bars", "main 조건 평가 CSV 없음")
    res = {e.key: {v: ent_metric(e, v) for v, _, _ in MAIN_METRICS} for e in ents}
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    x = np.arange(len(ents))
    for ax, (v, name, pct) in zip(axes, MAIN_METRICS):
        for i, e in enumerate(ents):
            bar_ci(ax, [i], [res[e.key][v]], e.color, pct=pct)
        ax.set_xticks(x, [e.label for e in ents], rotation=40, ha="right")
        ax.set_ylabel(name + (" (%)" if pct else " (낮을수록 좋음)"))
        ax.set_title(name)
        if v == "placement":
            ax.axhline(4.5, color="#8c8c8c", ls="--", lw=1)
    fig.suptitle("기본 로비 1000판 평가: 학습 정책 vs 규칙 봇 (에이전트: 시드 평균 ± 95% CI, 봇: 판 단위 CI)")
    fig.tight_layout()
    A.save(fig, "fig_main_bars.png")
    rows = [[e.label, f"{len(e.runs)} run / {len(e.games)}판"] +
            [fmt(res[e.key][v], pct) for v, _, pct in MAIN_METRICS] for e in ents]
    tab = md_table(["정책", "표본", "평균 등수", "4등 이내", "1등", "7·8등"], rows)
    A.save_md("# 메인 결과 (기본 로비)\n\n" + tab, "tab_main.md")
    body = [tab]
    if len(agents) == 2:
        body.append("- 평균 등수: " + compare(res["dqn"]["placement"], res["ppo"]["placement"], "DQN", "PPO"))
        body.append("- 1등 비율: " + compare(res["dqn"]["win"], res["ppo"]["win"], "DQN", "PPO", pct=True))
    if bots:
        good_bots = [b for b in bots if b.key != "bot_random"] or bots
        best_bot = min(good_bots, key=lambda b: res[b.key]["placement"]["mean"])
        best_ag = min(agents, key=lambda a: res[a.key]["placement"]["mean"])
        body.append("- 가장 좋은 학습 정책 vs 가장 강한 봇 (평균 등수): " + compare(
            res[best_ag.key]["placement"], res[best_bot.key]["placement"], best_ag.label, best_bot.label)
            + " 봇 CI는 판 단위이므로 시드 CI보다 좁게 나온다.")
    A.section("메인 결과 (fig_main_bars.png, tab_main.md)", "\n".join(body))


# ------------------------------------------------------------------ 3. 보상 비교
def fig_reward_ablation(A: Analyzer) -> None:
    algo, ents = None, []
    for a in ["dqn", "ppo"]:
        cand = []
        for rw in ["ranker", "symmetric", "ranker_centered"]:
            e = A.ent(rw, REWARD_KO[rw], None, list(A.select(a, reward=rw).run))
            if e:
                cand.append(e)
        if len(cand) >= 2:
            algo, ents = a, cand
            break
    if not ents:
        return A.skip("fig_reward_ablation", "같은 알고리즘에서 보상 2종 이상 평가 결과 없음")
    colors = ["#257de0", "#f47230", "#00b894"]
    for e, c in zip(ents, colors):
        e.color = c
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    w = 0.8 / len(ents)
    res = {}
    for i, e in enumerate(ents):
        g = add_game_cols(e.games)
        dist = []
        for p in range(1, 9):
            dist.append(ci_scalar(g.assign(_p=(g.placement == p).astype(float)), "_p", e.unit))
        bar_ci(axes[0], np.arange(1, 9) + (i - (len(ents) - 1) / 2) * w, dist, e.color, w, e.label, pct=True)
        res[e.key] = {v: ci_scalar(g, v, e.unit) for v in ["placement", "win", "bot2", "used_loss",
                                                          "n_loss_mode_rounds"]}
        bar_ci(axes[1], [i], [res[e.key]["bot2"]], e.color, pct=True)
        bar_ci(axes[2], [i], [res[e.key]["used_loss"]], e.color, pct=True)
    axes[0].set_xticks(range(1, 9), [f"{p}등" for p in range(1, 9)])
    axes[0].set_ylabel("판 비율 (%)")
    axes[0].set_title("순위 분포")
    axes[0].legend()
    for ax, t in [(axes[1], "7·8등 비율 (%)"), (axes[2], "연패 운영을 쓴 판 비율 (%)")]:
        ax.set_xticks(range(len(ents)), [e.label for e in ents], rotation=20)
        ax.set_ylabel(t)
        ax.set_title(t.split(" (")[0])
    fig.suptitle(f"보상 비교 ({ALGO_KO[algo]}, 기본 로비 1000판, 시드 평균 ± 95% CI)")
    fig.tight_layout()
    A.save(fig, "fig_reward_ablation.png")
    r, s = res[ents[0].key], res[ents[1].key]
    rows = [[e.label, len(e.runs)] + [fmt(res[e.key][v], v in ("win", "bot2", "used_loss"))
                                       for v in ["placement", "win", "bot2", "used_loss", "n_loss_mode_rounds"]]
            for e in ents]
    body = [md_table(["보상", "시드", "평균 등수", "1등", "7·8등", "연패 사용 판", "판당 연패 라운드"], rows),
            f"- 7·8등 비율: " + compare(r["bot2"], s["bot2"], ents[0].label, ents[1].label, pct=True),
            f"- 1등 비율: " + compare(r["win"], s["win"], ents[0].label, ents[1].label, pct=True),
            f"- 연패 운영 사용: " + compare(r["used_loss"], s["used_loss"], ents[0].label, ents[1].label, pct=True),
            "- 예상(spec §7.3): 비대칭 보상이 하위권 손실을 키워 7·8등 회피·연패 운영을 늘린다. 위 비교가 이를 지지하는지는 CI 겹침 여부로 판단한다."]
    A.section(f"보상 비교 (fig_reward_ablation.png)", "\n".join(body))


# ------------------------------------------------------------------ 4. 하이퍼파라미터
HP_FAMILIES = [("ppo", "ent_coef", "PPO 엔트로피 계수"), ("ppo", "lr", "PPO 학습률"),
               ("dqn", "eps_decay_frac", "DQN ε 감소 비율"), ("dqn", "lr", "DQN 학습률")]


def fig_hparams(A: Analyzer) -> None:
    fams = []
    for algo, f, name in HP_FAMILIES:
        r = A.select(algo, vary=f)
        vals = sorted(set(r[f]))
        rows = []
        for v in vals:
            e = A.ent(f"{f}={v:g}", f"{v:g}", ALGO_COLOR[algo], list(r[np.isclose(r[f], v)].run))
            if e:
                rows.append((v, e, ent_metric(e, "placement")))
        if len(rows) >= 2:
            fams.append((algo, f, name, rows))
        else:
            A.skip(f"fig_hparams/{name}", f"평가된 값 {len(rows)}개 (2개 이상 필요)")
    if not fams:
        return A.skip("fig_hparams", "비교 가능한 하이퍼파라미터 그룹 없음")
    fig, axes = plt.subplots(1, len(fams), figsize=(4.2 * len(fams), 4.2), squeeze=False)
    body = []
    for ax, (algo, f, name, rows) in zip(axes[0], fams):
        for i, (v, e, r) in enumerate(rows):
            bar_ci(ax, [i], [r], e.color)
            ax.text(i, r["mean"] + r["half"] + 0.05, f"{r['mean']:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(rows)), [f"{v:g}" + (" (기본)" if np.isclose(v, HP_DEFAULT[algo][f]) else "")
                                          for v, _, _ in rows])
        ax.set_xlabel(name)
        ax.set_ylabel("평균 등수 (낮을수록 좋음)")
        ax.axhline(4.5, color="#8c8c8c", ls="--", lw=1)
        ax.set_title(name)
        default = next((r for v, _, r in rows if np.isclose(v, HP_DEFAULT[algo][f])), None)
        best_v, _, best = min(rows, key=lambda t: t[2]["mean"])
        cells = ", ".join(f"{v:g}: {fmt(r)} (시드 {len(e.runs)})"
                          for v, e, r in rows)
        line = f"- {name} — {cells}."
        if default is not None and not np.isclose(best_v, HP_DEFAULT[algo][f]):
            line += " 가장 좋은 값 vs 기본값: " + compare(best, default, f"{best_v:g}", "기본")
        body.append(line)
    fig.suptitle("하이퍼파라미터별 최종 평균 등수 (기본 로비 1000판, 시드 평균 ± 95% CI)")
    fig.tight_layout()
    A.save(fig, "fig_hparams.png")
    A.section("하이퍼파라미터 (fig_hparams.png)", "\n".join(body))


# ------------------------------------------------------------------ 5. 로비 변형 표
def tab_lobby_variants(A: Analyzer) -> None:
    conds = [(f"{ALGO_KO[a]} (기본 로비 학습)", list(A.select(a).run)) for a in ["dqn", "ppo"]]
    conds += [(f"{ALGO_KO[a]} (랜덤 로비 학습)", list(A.select(a, lobby="random").run)) for a in ["dqn", "ppo"]]
    lobbies = ["default"] + LOBBY_VARIANTS
    rows, res, any_var = [], {}, False
    for label, runs in conds:
        if not runs:
            continue
        cells = []
        for lob in lobbies:
            e = A.ent(label, label, None, runs, lobby=lob)
            r = ent_metric(e, "placement") if e else None
            res[(label, lob)] = r
            any_var |= bool(e) and lob != "default"
            cells.append(fmt(r) + (f" ({len(e.runs)})" if e else ""))
        rows.append([label] + cells)
    if not any_var:
        return A.skip("tab_lobby_variants", "로비 변형 평가 CSV(<run>__<lobby>.csv) 없음")
    tab = md_table(["학습 조건 (시드 수)"] + [LOBBY_KO[l] for l in lobbies], rows)
    A.save_md("# 로비 변형별 평균 등수 (1000판, 시드 평균 ± 95% CI)\n\n칸 = 평균 등수 (평가된 시드 수)\n\n" + tab,
              "tab_lobby_variants.md")
    body = [tab]
    a, b = "DQN (기본 로비 학습)", "DQN (랜덤 로비 학습)"
    for lob in LOBBY_VARIANTS:
        if res.get((a, lob)) is not None and res.get((b, lob)) is not None:
            body.append(f"- {LOBBY_KO[lob]}: " + compare(res[(a, lob)], res[(b, lob)], "기본 로비 학습", "랜덤 로비 학습"))
    body.append("- 로비마다 봇 구성이 달라 평균 등수의 절대값은 로비끼리 비교하지 않는다. 같은 로비 안에서 학습 조건끼리만 비교한다.")
    A.section("로비 변형 (tab_lobby_variants.md)", "\n".join(body))


# ------------------------------------------------------------------ 6. 행동 분석
def tercile(x: pd.Series, labels) -> pd.Series:
    return pd.qcut(x.rank(method="first"), len(labels), labels=labels)


def fig_line_by_augment(A: Analyzer, agents: list[Ent]) -> None:
    if not agents:
        return A.skip("fig_line_by_augment", "에이전트 평가 없음")
    fig, axes = plt.subplots(len(agents), 2, figsize=(11, 3.8 * len(agents)), squeeze=False)
    body, labels = [], ["하위", "중간", "상위"]
    for row, e in zip(axes, agents):
        g = add_game_cols(e.games)
        for ax, col, name in [(row[0], "aug_econ_sum", "증강 경제 점수"), (row[1], "aug_combat_sum", "증강 전투 점수")]:
            g["_t"] = tercile(g[col], labels)
            for j, line in enumerate(LINES):
                t = ci_table(g.assign(_v=(g.final_line == line).astype(float)), "_t", "_v", e.unit)
                bar_ci(ax, np.arange(3) + (j - 1) * 0.27, [t.loc[l] if l in t.index else None for l in labels],
                       LINE_COLOR[line], 0.27, LINE_KO[line], pct=True)
                if line == "reroll":
                    body.append(f"- {e.label}, {name} 상위 vs 하위 3분위의 리롤 라인 비율: "
                                + compare(t.loc["상위"], t.loc["하위"], "상위", "하위", pct=True))
            ax.set_xticks(range(3), [f"{l} 1/3" for l in labels])
            ax.set_xlabel(name + " 3분위")
            ax.set_ylabel("최종 라인 비율 (%)")
            ax.set_title(f"{e.label}: {name}별 최종 라인")
            ax.legend(ncol=3, fontsize=8)
    fig.suptitle("증강 성격별 최종 라인 분포 (시드 평균 ± 95% CI)")
    fig.tight_layout()
    A.save(fig, "fig_line_by_augment.png")
    A.section("증강 성격별 최종 라인 (fig_line_by_augment.png)", "\n".join(body))


def fig_tier_pattern(A: Analyzer, agents: list[Ent]) -> None:
    if not agents:
        return A.skip("fig_tier_pattern", "에이전트 평가 없음")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    panels = [("win", "1등 비율 (%)"), ("bot2", "7·8등 비율 (%)"), ("used_loss", "연패 운영을 쓴 판 비율 (%)"),
              ("allin", "올인 리롤(전부) 라운드 비율 (%)")]
    body = []
    for k, e in enumerate(agents):
        g = add_game_cols(e.games)
        d = A.decisions(e)
        if len(d):
            g = g.merge(d.groupby(["run", "game"]).allin.mean().rename("allin").reset_index(), on=["run", "game"],
                        how="left")
        else:
            g["allin"] = np.nan
        g["_band"] = np.where(g.aug_tier_sum <= 1, "low", np.where(g.aug_tier_sum >= 3, "high", "mid"))
        off = (k - (len(agents) - 1) / 2) * 0.12
        for ax, (v, name) in zip(axes.flat, panels):
            t = ci_table(g, "aug_tier_sum", v, e.unit)
            t = t[t.n_games >= 20]
            ax.errorbar(t.index + off, 100 * t["mean"], yerr=100 * t["half"], color=e.color, marker="o",
                        capsize=3, label=e.label)
            ax.set_xlabel("증강 등급 합 (실버 0 · 골드 1 · 프리즘 2)")
            ax.set_ylabel(name)
            ax.set_title(name.split(" (")[0])
        band = {v: ci_table(g, "_band", v, e.unit) for v in ["win", "bot2", "used_loss"]}
        get = lambda v, b: band[v].loc[b] if b in band[v].index else None  # noqa: E731
        body.append(f"- {e.label} 1등 비율, 등급 합 ≥3 vs ≤1: " + compare(get("win", "high"), get("win", "low"),
                                                                     "≥3", "≤1", pct=True))
        body.append(f"- {e.label} 7·8등 비율, 등급 합 ≤1 vs ≥3: " + compare(get("bot2", "low"), get("bot2", "high"),
                                                                       "≤1", "≥3", pct=True))
        body.append(f"- {e.label} 연패 운영 사용, 등급 합 ≤1 vs ≥3: " + compare(
            get("used_loss", "low"), get("used_loss", "high"), "≤1", "≥3", pct=True))
    axes[0, 0].legend()
    fig.suptitle("증강 등급 패턴별 성적과 행동 — '고점 판 1등 / 망한 판 7·8등 회피' 검증 (판 20개 이상 칸만)")
    fig.tight_layout()
    A.save(fig, "fig_tier_pattern.png")
    A.section("증강 등급 패턴 (fig_tier_pattern.png)", "\n".join(body))


def fig_free_reroll_line(A: Analyzer, agents: list[Ent], bots: list[Ent]) -> None:
    ents = agents + [b for b in bots if b.key != "bot_random"]
    if not ents:
        return A.skip("fig_free_reroll_line", "평가 없음")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    body = []
    for i, e in enumerate(ents):
        g = add_game_cols(e.games)
        t = ci_table(g, "got_free_reroll_aug", "is_reroll", e.unit)
        rows = [t.loc[k] if k in t.index else None for k in [0, 1]]
        bar_ci(ax, [i - 0.2], [rows[0]], e.color, 0.38, pct=True)
        bar_ci(ax, [i + 0.2], [rows[1]], e.color, 0.38, pct=True)
        ax.patches[-1].set_hatch("///")
        if not e.is_bot:
            body.append(f"- {e.label} 리롤 라인 비율, 리롤 뭉치 보유 vs 미보유: "
                        + compare(rows[1], rows[0], "보유", "미보유", pct=True)
                        + (f" (보유 {int(rows[1]['n_games'])}판)" if rows[1] is not None else ""))
    ax.set_xticks(range(len(ents)), [e.label for e in ents], rotation=20)
    ax.set_ylabel("최종 리롤 라인 비율 (%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#bbbbbb", label="리롤 뭉치 미보유"),
                       Patch(facecolor="#bbbbbb", hatch="///", label="리롤 뭉치 보유")])
    ax.set_title("리롤 뭉치 보유 여부별 최종 리롤 라인 선택률 (최종 보유 기준)")
    A.save(fig, "fig_free_reroll_line.png")
    body.append("- 최종 보유 기준이라 '라인에 맞는 증강을 골랐다'와 구분되지 않는다. 결정 시점 분석(fig_decision_time_conditioning) 참고.")
    A.section("리롤 뭉치와 리롤 라인 (fig_free_reroll_line.png)", "\n".join(body))


def fig_dmg_by_items(A: Analyzer, agents: list[Ent], bots: list[Ent]) -> None:
    ents = agents + [b for b in bots if b.key != "bot_random"]
    if not ents:
        return A.skip("fig_dmg_by_items", "평가 없음")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    body = []
    for k, e in enumerate(ents):
        g = add_game_cols(e.games)
        g["_d"] = (g.items_ad - g.items_ap).clip(-4, 4)
        t = ci_table(g, "_d", "is_ad", e.unit)
        t = t[t.n_games >= 20]
        ax.errorbar(t.index + (k - len(ents) / 2) * 0.06, 100 * t["mean"], yerr=100 * t["half"], color=e.color,
                    marker="o" if not e.is_bot else "s", ls="-" if not e.is_bot else ":", capsize=3, label=e.label)
        if not e.is_bot:
            g["_side"] = np.where(g._d >= 2, "ad", np.where(g._d <= -2, "ap", "mid"))
            s = ci_table(g, "_side", "is_ad", e.unit)
            if {"ad", "ap"} <= set(s.index):
                body.append(f"- {e.label} AD 캐리 비율, AD 재료 2개 이상 많음 vs AP 재료 2개 이상 많음: "
                            + compare(s.loc["ad"], s.loc["ap"], "AD 우세", "AP 우세", pct=True))
    ax.set_xlabel("최종 보유 AD 재료 - AP 재료 (±4에서 자름)")
    ax.set_ylabel("AD 캐리 선택 비율 (%)")
    ax.set_title("보유 재료 균형별 AD 캐리 선택 (최종 상태, 판 20개 이상 칸만)")
    ax.legend(fontsize=8)
    A.save(fig, "fig_dmg_by_items.png")
    body.append("- 최종 재료는 회전초밥 선택의 결과이기도 해서 역인과가 섞인다. 결정 시점 분석의 '회전초밥 전' 구간 참고.")
    A.section("재료 균형과 캐리 유형 (fig_dmg_by_items.png)", "\n".join(body))


def _sr_key(s: str):
    a, b = str(s).split("-")
    return int(a), int(b)


def fig_commit_round(A: Analyzer, agents: list[Ent]) -> None:
    if not agents:
        return A.skip("fig_commit_round", "에이전트 평가 없음")
    fig, axes = plt.subplots(1, len(agents), figsize=(7 * len(agents), 4.2), squeeze=False)
    body = []
    for ax, e in zip(axes[0], agents):
        g = e.games.dropna(subset=["last_pivot_round"]).copy()
        g["_sr"] = g.last_pivot_round.map(_sr_key)
        order = sorted(set(g._sr))
        for line in LINES:
            rows = []
            for sr in order:
                v = g.assign(_v=((g._sr == sr) & (g.final_line == line)).astype(float))
                rows.append(ci_scalar(v, "_v", e.unit))
            m = np.array([r["mean"] for r in rows]) * 100
            h = np.array([r["half"] for r in rows]) * 100
            if m.sum() == 0:
                continue
            ax.plot(range(len(order)), m, color=LINE_COLOR[line], marker="o", markersize=3, label=f"최종 {LINE_KO[line]}")
            ax.fill_between(range(len(order)), m - h, m + h, color=LINE_COLOR[line], alpha=0.2, lw=0)
        step = max(1, len(order) // 12)
        ax.set_xticks(range(0, len(order), step), [sr_label(order[i]) for i in range(0, len(order), step)],
                      rotation=45)
        ax.set_xlabel("마지막 라인 변경 라운드 (스테이지-라운드)")
        ax.set_ylabel("판 비율 (%)")
        ax.set_title(f"{e.label}: 라인 확정 시점")
        ax.legend()
        early = ci_scalar(g.assign(_v=(g._sr < (4, 1)).astype(float)), "_v", e.unit)
        body.append(f"- {e.label}: 4-1 이전에 라인을 확정한 판 비율 {fmt(early, True)}.")
    fig.suptitle("최종 라인별 라인 확정(마지막 피벗) 라운드 분포 (시드 평균 ± 95% CI)")
    fig.tight_layout()
    A.save(fig, "fig_commit_round.png")
    A.section("라인 확정 시점 (fig_commit_round.png)", "\n".join(body))


def fig_lossstreak_by_early_power(A: Analyzer, agents: list[Ent]) -> None:
    if not agents:
        return A.skip("fig_lossstreak_by_early_power", "에이전트 평가 없음")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["1분위\n(약함)", "2분위", "3분위", "4분위\n(강함)"]
    body = []
    for k, e in enumerate(agents):
        g = add_game_cols(e.games).dropna(subset=["early_power_pct"])
        g["_q"] = tercile(g.early_power_pct, labels)
        off = (k - (len(agents) - 1) / 2) * 0.35
        for ax, v, name in [(axes[0], "n_loss_mode_rounds", "판당 연패 운영 라운드 수"),
                            (axes[1], "placement", "평균 등수 (낮을수록 좋음)")]:
            t = ci_table(g, "_q", v, e.unit)
            bar_ci(ax, np.arange(4) + off, [t.loc[l] for l in labels], e.color, 0.35, e.label)
            ax.set_xticks(range(4), labels)
            ax.set_xlabel("2-1 시점 보드 파워 백분위 4분위")
            ax.set_ylabel(name)
        lr = ci_table(g, "_q", "n_loss_mode_rounds", e.unit)
        b2 = ci_table(g, "_q", "bot2", e.unit)
        body.append(f"- {e.label} 연패 운영 라운드, 초반 약함(1분위) vs 강함(4분위): "
                    + compare(lr.loc[labels[0]], lr.loc[labels[3]], "1분위", "4분위"))
        body.append(f"- {e.label} 1분위 판의 7·8등 비율 {fmt(b2.loc[labels[0]], True)} "
                    f"(4분위 {fmt(b2.loc[labels[3]], True)}).")
    axes[0].set_title("초반 파워별 연패 운영 사용")
    axes[1].set_title("초반 파워별 평균 등수")
    axes[0].legend()
    fig.suptitle("초반 파워 4분위별 연패 운영과 성적 — '망한 판 6등 사수' 검증 (시드 평균 ± 95% CI)")
    fig.tight_layout()
    A.save(fig, "fig_lossstreak_by_early_power.png")
    A.section("초반 파워와 연패 운영 (fig_lossstreak_by_early_power.png)", "\n".join(body))


def fig_level_timeline(A: Analyzer, agents: list[Ent], bots: list[Ent]) -> None:
    ents = [e for e in agents + [b for b in bots if b.key != "bot_random"] if len(A.decisions(e))]
    if not ents:
        return A.skip("fig_level_timeline", "결정 로그 없음")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    srs = sorted({int(c) for e in ents for c in A.decisions(e).eval("stage * 10 + round") if c < 70})
    pos = {sr: i for i, sr in enumerate(srs)}
    body = []
    for e in ents:
        d = A.decisions(e)
        d = d[d.stage <= 6].assign(_sr=lambda x: x.stage * 10 + x["round"])
        t = ci_table(d, "_sr", "level", e.unit)
        t = t[t.n_games >= 30]
        x = [pos[sr] for sr in t.index]
        ax.errorbar(x, t["mean"], yerr=t["half"], color=e.color, marker="o" if not e.is_bot else None,
                    markersize=3, ls="-" if not e.is_bot else ":", lw=2 if not e.is_bot else 1.5, capsize=2,
                    label=e.label)
        if 41 in t.index:
            body.append(f"- {e.label}: 4-1 결정 시점 평균 레벨 {fmt(t.loc[41])} (표준 곡선 8).")
    std = [(pos[s * 10 + r], lv) for (s, r), lv in STD_LEVEL.items() if s * 10 + r in pos]
    ax.step([p for p, _ in std], [lv for _, lv in std], where="post", color="black", ls="--", lw=1.2,
            label="상위권 표준 곡선 (spec §5.2)")
    ax.set_xticks(range(len(srs)), [f"{s // 10}-{s % 10}" for s in srs], rotation=60, fontsize=8)
    ax.set_xlabel("라운드 (스테이지-라운드, 라운드 결정 시점 = 그 라운드 레벨업 전)")
    ax.set_ylabel("평균 레벨")
    ax.set_title("라운드별 평균 레벨: 학습 정책 vs 봇 (판 30개 이상 칸만, 탈락한 판은 빠짐)")
    ax.legend(fontsize=8, ncol=2)
    A.save(fig, "fig_level_timeline.png")
    body.append("- 뒤 라운드일수록 살아남은 판만 남으므로(생존 편향) 후반 평균 레벨은 해석에 주의한다.")
    A.section("레벨 타임라인 (fig_level_timeline.png)", "\n".join(body))


# ------------------------------------------------------------------ 추가 1. 결정 시점 기준 조건부 분석
def event_study(d: pd.DataFrame, flag: str, before: int = 3, after: int = 3) -> pd.DataFrame:
    """증강 획득(그 증강을 처음 보유한 라운드 결정 = rel 0) 전후 라운드 결정의 리롤 라인 선택.
    base = 같은 run에서 그 증강을 끝까지 갖지 못한 판들의 같은 (스테이지, 라운드) 리롤 라인 비율."""
    t0 = d[d[flag]].groupby(["run", "game"]).pos.min().rename("t0")
    x = d.join(t0, on=["run", "game"])
    base = x[x.t0.isna()].groupby(["run", "stage", "round"]).is_reroll.mean().rename("base")
    a = x[x.t0.notna()].copy()
    a["rel"] = (a.pos - a.t0).astype(int)
    a = a[a.rel.between(-before, after - 1)].join(base, on=["run", "stage", "round"]).dropna(subset=["base"])
    a["window"] = np.where(a.rel < 0, "before", "after")
    a["excess"] = a.is_reroll - a.base
    return a


def event_summary(a: pd.DataFrame, unit: str) -> dict:
    pg = a.groupby(["run", "game", "window"])[["is_reroll", "base", "excess"]].mean().reset_index()
    out = {}
    for w in ["before", "after"]:
        s = pg[pg.window == w]
        out[w] = {v: ci_scalar(s, v, unit) for v in ["is_reroll", "base", "excess"]}
    # 이중차분: (획득 후 초과분) - (획득 전 초과분). 미획득 판의 같은 라운드 추세(후반일수록 리롤 증가)를 뺀다.
    wide = pg.pivot_table(index=["run", "game"], columns="window", values="excess").dropna()
    jump = (wide["after"] - wide["before"]).rename("jump").reset_index() if len(wide) else \
        pd.DataFrame(columns=["run", "game", "jump"])
    out["jump"] = ci_scalar(jump, "jump", unit) if len(jump) else None
    out["n_games"] = a[["run", "game"]].drop_duplicates().shape[0]
    return out


def judge_event(s: dict) -> str:
    pre, jump = s["before"]["excess"], s["jump"]
    if s["n_games"] < 20:
        return "표본 부족(획득 판 20개 미만)으로 판단 보류."
    if sig_pos(pre) and sig_pos(jump):
        if jump["mean"] >= 2 * pre["mean"]:
            return (f"획득 전에도 약한 선행 경향(+{100 * pre['mean']:.0f}%p)이 있지만, 획득 후 추가 상승(+{100 * jump['mean']:.0f}%p)이 "
                    "훨씬 크다 → 주로 증강을 보고 라인을 바꿨다(역인과로만 설명되지 않음).")
        return "획득 전부터 리롤 비율이 미획득 판보다 높았고, 획득 후 더 올랐다 → 양방향(라인→증강 선택과 증강→라인 전환이 섞임)."
    if sig_pos(pre):
        return "획득 전부터 리롤 비율이 미획득 판보다 높았고 획득 후 상승은 뚜렷하지 않다 → 라인을 먼저 정하고 그에 맞는 증강을 고른 경향(역인과)."
    if sig_pos(jump):
        return "획득 전에는 미획득 판과 차이가 뚜렷하지 않고 획득 후 리롤 비율이 올랐다 → 증강을 보고 라인을 바꾼 것으로 읽힌다(역인과 아님)."
    return "획득 전후 모두 차이가 뚜렷하지 않다 → 이 증강에 따른 라인 전환 근거 없음."


def fig_decision_time_conditioning(A: Analyzer, agents: list[Ent]) -> dict:
    ents = [e for e in agents if len(A.decisions(e))]
    if not ents:
        A.skip("fig_decision_time_conditioning", "에이전트 결정 로그 없음")
        return {}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    rows, body, verdicts = [], [], {}
    for k, e in enumerate(ents):
        d = A.decisions(e)
        off = (k - (len(ents) - 1) / 2) * 0.12
        for ax, (flag, aug) in zip(axes[:2], AUG_FLAGS.items()):
            a = event_study(d, flag)
            if a.empty:
                rows.append([e.label, aug, 0] + ["—"] * 6)
                continue
            t = ci_table(a, "rel", "is_reroll", e.unit)
            b = ci_table(a, "rel", "base", e.unit)
            ax.errorbar(t.index + off, 100 * t["mean"], yerr=100 * t["half"], color=e.color, marker="o", capsize=3,
                        label=f"{e.label}: 획득한 판")
            ax.plot(b.index + off, 100 * b["mean"], color=e.color, ls="--", lw=1.3, label=f"{e.label}: 같은 라운드 미획득 판")
            s = event_summary(a, e.unit)
            verdicts[(e.key, aug)] = judge_event(s)
            rows.append([e.label, aug, s["n_games"], fmt(s["before"]["is_reroll"], True),
                         fmt(s["before"]["base"], True), fmt(s["after"]["is_reroll"], True),
                         fmt(s["after"]["base"], True), fmt(s["before"]["excess"], True), fmt(s["jump"], True)])
            body.append(f"- {e.label}, {aug}: 획득 판 {s['n_games']}개. 획득 전 3결정 리롤 라인 "
                        f"{fmt(s['before']['is_reroll'], True)} (같은 라운드 미획득 판 {fmt(s['before']['base'], True)}), "
                        f"획득 후 3결정 {fmt(s['after']['is_reroll'], True)} (미획득 {fmt(s['after']['base'], True)}). "
                        + sign_text(s["before"]["excess"], "획득 전 초과분") + " "
                        + sign_text(s["jump"], "이중차분(후 초과 - 전 초과)") + f" **판정: {verdicts[(e.key, aug)]}**")
        # 재료 구간별 AP 캐리 선택
        for sub, name, ls in [(d[d.stage >= 2], "2-1 이후 전체 결정", "-"),
                              (d[(d.stage == 2) & d["round"].isin([1, 2, 3])], "첫 회전초밥 전(2-1~2-3)", ":")]:
            sub = sub.dropna(subset=["mat_bin"])
            t = ci_table(sub, "mat_bin", "is_ap", e.unit).reindex(MAT_BINS)
            t = t.where(t.n_games >= 20)
            axes[2].errorbar(np.arange(5) + off, 100 * t["mean"], yerr=100 * t["half"].fillna(0), color=e.color,
                             marker="o", ls=ls, capsize=3, label=f"{e.label}: {name}")
            if MAT_BINS[0] in t.index and MAT_BINS[4] in t.index and not t.loc[[MAT_BINS[0], MAT_BINS[4]]].isna().any().any():
                body.append(f"- {e.label} AP 캐리 선택, {name}: " + compare(
                    t.loc[MAT_BINS[4]], t.loc[MAT_BINS[0]], "AP≥2×AD", "AD≥2×AP", pct=True))
    for ax, aug in zip(axes[:2], AUG_FLAGS.values()):
        ax.axvline(-0.5, color="#8c8c8c", lw=1)
        ax.set_xlabel(f"'{aug}' 획득 기준 상대 라운드 결정 (0 = 처음 보유한 결정)")
        ax.set_ylabel("리롤 라인 선택 비율 (%)")
        ax.set_title(f"{aug} 획득 전후 리롤 라인 선택")
        ax.legend(fontsize=7)
    axes[2].set_xticks(range(5), MAT_BINS)
    axes[2].set_xlabel("결정 시점 보유 재료 (완성템 안 재료 포함)")
    axes[2].set_ylabel("AP 캐리 선택 비율 (%)")
    axes[2].set_title("결정 시점 재료 균형별 AP 캐리 선택")
    axes[2].legend(fontsize=7)
    fig.suptitle("결정 시점 기준 조건부 행동 (라운드 결정 단위, 판 20개 이상 칸만, 95% CI)")
    fig.tight_layout()
    A.save(fig, "fig_decision_time_conditioning.png")
    tab = md_table(["정책", "증강", "획득 판", "획득 전 리롤", "(미획득 같은 라운드)", "획득 후 리롤",
                    "(미획득 같은 라운드)", "획득 전 초과분", "이중차분 (후 초과 - 전 초과)"], rows)
    A.save_md("# 결정 시점 기준 조건부 분석\n\n"
              "획득 전 = 그 증강을 처음 보유한 라운드 결정 직전 3개, 획득 후 = 그 결정부터 3개. "
              "괄호 = 같은 run에서 그 증강을 끝내 얻지 못한 판들의 같은 (스테이지, 라운드) 리롤 라인 비율. "
              "초과분 = 획득 판 − 미획득 판. 이중차분 = 획득 후 초과분 − 획득 전 초과분(라운드 추세 제거). "
              "판 단위로 평균한 뒤 CI(시드 ≥2이면 시드 단위).\n\n" + tab,
              "tab_decision_time.md")
    body.insert(0, "증강: 획득 직전·직후 라운드 결정을 같은 라운드의 미획득 판과 비교한다. 획득 전부터 리롤이 많으면 "
                   "'라인을 먼저 정하고 증강을 골랐다'(역인과), 획득 후에만 늘면 '증강을 보고 라인을 바꿨다'로 읽는다. "
                   "재료: 첫 회전초밥(2-4) 전 재료는 PvE 무작위 드롭이라 정책이 고른 것이 아니다(2-1 증강 일부가 아이템을 줄 수 있음). "
                   "이 구간에서도 재료 쪽 캐리를 고르면 '재료→캐리' 방향의 근거가 된다.\n")
    A.section("추가 1. 결정 시점 기준 조건부 분석 (fig_decision_time_conditioning.png, tab_decision_time.md)",
              tab + "\n" + "\n".join(body))
    return verdicts


CONT_CPS = [("32", "3-2"), ("41", "4-1"), ("51", "5-1")]


def contention_frame(A: Analyzer, e: Ent) -> pd.DataFrame:
    """run별 경합 기록 → 긴 표(run, game, cp, chosen, others, less). 출처: <eval>/<run>__contention.csv
    (scripts/eval_contention.py, 같은 판 집합) 또는 평가 CSV 자체의 others_line_* 열(3차 파일럿 래퍼 형식)."""
    frames = []
    for run in e.runs:
        p = A.eval_dir / (f"bot_{run}__contention.csv" if e.is_bot else f"{run}__contention.csv")
        g = A.read(p)
        base = e.games[e.games.run == run]
        if g is not None:
            chk = g.merge(base[["game", "placement"]], on="game", suffixes=("", "_eval"))
            bad = int((chk.placement != chk.placement_eval).sum())
            if bad:
                A.log(f"{p.name}: 평가 CSV와 등수가 다른 판 {bad}개 (판 집합·정책 확인 필요)")
        elif any(f"others_line_{cp}" in base.columns for cp, _ in CONT_CPS):
            g = base
        else:
            continue
        for cp, label in CONT_CPS:
            oc, cc = f"others_line_{cp}", f"chosen_line_{cp}"
            if oc not in g.columns:
                continue
            x = g[g[oc].notna() & (g[oc].astype(str) != "")]
            cnt = [[int(v) for v in str(o).split(";")] for o in x[oc]]
            ch = x[cc].astype(int).tolist()
            # 같은 종류의 다른 캐리 유형 = 라인 index의 마지막 비트만 바꾼 것 (index = 종류*2 + AD/AP)
            less = [np.nan if c[i] == c[i ^ 1] else float(c[i] < c[i ^ 1]) for c, i in zip(cnt, ch)]
            frames.append(pd.DataFrame({"run": run, "game": x.game.to_numpy(), "cp": label,
                                        "chosen": [c[i] for c, i in zip(cnt, ch)],
                                        "others": [(sum(c) - c[i]) / 5 for c, i in zip(cnt, ch)], "less": less}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fig_contention(A: Analyzer, agents: list[Ent], bots: list[Ent]) -> None:
    data = [(e, contention_frame(A, e)) for e in agents + bots]
    data = [(e, f) for e, f in data if len(f)]
    if not data:
        return A.skip("fig_contention", "경합 기록 없음 (<run>__contention.csv 없음 — scripts/eval_contention.py로 생성)")
    cps = [label for _, label in CONT_CPS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    w = 0.8 / len(data)
    rows, body = [], []

    def get(t, c):
        return t.loc[c] if c in t.index else None

    for k, (e, f) in enumerate(data):
        ch, ot = ci_table(f, "cp", "chosen", e.unit), ci_table(f, "cp", "others", e.unit)
        ls = ci_table(f.dropna(subset=["less"]), "cp", "less", e.unit)
        x = np.arange(len(cps)) + (k - (len(data) - 1) / 2) * w
        bar_ci(axes[0], x, [get(ch, c) for c in cps], e.color, w, f"{e.label}: 고른 라인")
        axes[0].scatter(x, [get(ot, c)["mean"] if get(ot, c) is not None else np.nan for c in cps], color="black",
                        marker="_", s=200, zorder=3, label="다른 5개 라인 평균" if k == 0 else None)
        bar_ci(axes[1], x, [get(ls, c) for c in cps], e.color, w, e.label, pct=True)
        for c in cps:
            if get(ch, c) is not None:
                rows.append([e.label, c, int(ch.loc[c, "n_games"]), fmt(ch.loc[c]), fmt(get(ot, c)),
                             fmt(get(ls, c), True)])
        if "5-1" in ch.index:
            body.append(f"- {e.label}, 5-1 고른 라인의 경합 수 vs 다른 5개 라인 평균: "
                        + compare(ch.loc["5-1"], ot.loc["5-1"], "고른 라인", "다른 라인 평균"))
        if "5-1" in ls.index:
            r = ls.loc["5-1"]
            body.append(f"- {e.label}, 5-1 같은 종류 안에서 덜 붐비는 캐리 유형을 고른 비율 {fmt(r, True)} "
                        + ("(50%와 CI가 겹쳐 뚜렷하지 않다)." if abs(r["mean"] - 0.5) <= r["half"]
                           else "(50%와 CI가 겹치지 않는다)."))
    axes[0].set_xticks(range(len(cps)), cps)
    axes[0].set_xlabel("라운드 결정 시점 (그 라운드 이후 첫 라운드 결정)")
    axes[0].set_ylabel("같은 라인(6종)의 다른 생존자 수 (명)")
    axes[0].set_title("고른 라인의 경합 vs 다른 5개 라인 평균(검은 선)")
    axes[0].legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    axes[1].axhline(50, color="#8c8c8c", ls="--", lw=1)
    axes[1].set_xticks(range(len(cps)), cps)
    axes[1].set_xlabel("라운드 결정 시점")
    axes[1].set_ylabel("덜 붐비는 캐리 유형 선택 비율 (%, 동률 제외)")
    axes[1].set_title("같은 라인 종류 안에서 덜 붐비는 AD/AP를 골랐나")
    axes[1].legend(fontsize=7)
    fig.suptitle("결정 시점 라인 경합 (scripts/eval_contention.py 기록, 95% CI)")
    fig.tight_layout()
    A.save(fig, "fig_contention.png")
    tab = md_table(["정책", "시점", "판 수", "고른 라인 경합", "다른 5개 라인 평균", "덜 붐비는 유형 선택"], rows)
    A.save_md("# 결정 시점 라인 경합\n\n경합 = 에이전트를 뺀 생존자 중 같은 라인(종류×AD/AP)인 인원. "
              "기본 로비는 봇 구성이 고정이라 경합 변화 폭이 작다.\n\n" + tab, "tab_contention.md")
    body.append("- 기본 로비는 봇 구성이 고정이라 경합이 판마다 크게 달라지지 않는다. 고른 라인의 경합이 낮은 것은 "
                "고정 전략(예: 봇이 덜 쓰는 캐리 유형)의 결과일 수도 있으므로, 라인 다양성이 있는 정책에서만 적응의 근거로 읽는다.")
    A.section("결정 시점 라인 경합 (fig_contention.png, tab_contention.md)", tab + "\n" + "\n".join(body))


# ------------------------------------------------------------------ 추가 2. 환경 반복 비교 (하드코딩)
ENV_ITER_ROWS = [
    # 출처: results/pilot.md §2 표 (ppo_3m / dqn_3m 1등 비율), results/pilot2.md §4 판정 표 (1차 열: 단일 라인 6종,
    # 조건부 행동 "증강에 따라 라인을 바꾸나" 0% / 0–4%)
    ["1차 파일럿", "보드 파워 v1, 기본 로비(랜덤봇 포함)", "76.7% / 59.0%", "94% / 39%", "없음 / 없음",
     "pilot.md §2, pilot2.md §4"],
    # 출처: results/pilot2.md §2 표 (ppo2 0.398 / dqn2 0.222), §4 판정 표 (55% / 33%, 리롤 뭉치 → 리롤 0% / 21%(없을 때 23%))
    ["2차 파일럿", "메타 반영 봇(빠른고밸류) 로비 + 재밸런스", "39.8% / 22.2%", "55% / 33%", "없음 / 없음",
     "pilot2.md §2, §4"],
    # 출처: results/pilot3.md §2 표 (ppo3 0.121 / dqn3 0.110), §5 판정 표 (100% / 30%, 리롤 도우미 55%·뭉치 46% vs 없음 18%)
    ["3차 파일럿", "보드 파워 v3 (기물 수·레벨 파워 제거)", "12.1% / 11.0%", "100% / 30%",
     "없음 / 있음 (리롤 도우미 보유 시 리롤 55% vs 셋 다 없음 18%, 최종 보유 기준)", "pilot3.md §2, §5"],
]


def tab_env_iterations(A: Analyzer, agents: list[Ent], verdicts: dict) -> None:
    rows = [r[:] for r in ENV_ITER_ROWS]
    by = {e.key: e for e in agents}
    if {"dqn", "ppo"} <= set(by):
        win = [fmt(ent_metric(by[a], "win"), True).split(" ±")[0] for a in ["ppo", "dqn"]]
        top = []
        for a in ["ppo", "dqn"]:
            g = add_game_cols(by[a].games)
            top.append(f"{100 * g.groupby('run').line6.agg(lambda s: s.value_counts(normalize=True).iloc[0]).mean():.0f}%")
        cond = []
        for a in ["ppo", "dqn"]:
            v = verdicts.get((a, "리롤 도우미"), "")
            cond.append("있음" if "역인과 아님" in v or "역인과로만" in v or "양방향" in v else "판정 보류" if "보류" in v else
                        "역인과" if "역인과" in v else "없음" if v else "—")
        rows.append(["본 실험 (자동)", "보드 파워 v3, 4M 스텝, 시드 평균", " / ".join(win), " / ".join(top),
                     " / ".join(cond) + " (결정 시점 기준, 리롤 도우미)", "summary.md 추가 1"])
    tab = md_table(["차수", "환경", "1등 비율 (PPO / DQN)", "최다 라인 비율 6종 (PPO / DQN)",
                    "조건부 라인 선택 (PPO / DQN)", "출처"], rows)
    A.save_md("# 환경 반복 비교\n\n1–3차 파일럿 값은 results/pilot*.md에서 옮겨 적은 것(시드 1개, 1000판). "
              "각 차수는 로비·보드 파워가 달라 1등 비율의 절대 비교는 '같은 로비의 봇 대비 위치'로만 읽는다.\n\n" + tab,
              "tab_env_iterations.md")
    A.section("추가 2. 환경 반복 비교 (tab_env_iterations.md)", tab +
              "\n- 1차→3차로 1등 비율(천장 효과)이 77%→12%로 줄었고, DQN에서 처음으로 조건부 라인 선택이 보였다. "
              "PPO는 매 차수 단일 라인으로 수렴했다(94% → 55% → 100%).")


# ------------------------------------------------------------------ 추가 3. PPO 엔트로피 계수별 다양성
def fig_ppo_entropy(A: Analyzer) -> None:
    r = A.select("ppo", vary="ent_coef")
    vals = sorted(set(r.ent_coef))
    per = []
    for v in vals:
        for run in r[np.isclose(r.ent_coef, v)].run:
            g = A.read(A.eval_path(run))
            d = A.read(A.eval_path(run).with_name(f"{run}_decisions.csv"))
            if g is None:
                continue
            g = add_game_cols(g)
            n_act = d[d.phase == "ROUND"].action.nunique() if d is not None else np.nan
            per.append({"ent": v, "run": run, "game": 0, "top_line": g.line6.value_counts(normalize=True).iloc[0],
                        "n_actions": n_act, "placement": g.placement.mean()})
    df = pd.DataFrame(per)
    if df.empty or df.ent.nunique() < 2:
        return A.skip("fig_ppo_entropy", f"평가된 PPO 엔트로피 계수 {0 if df.empty else df.ent.nunique()}개 (2개 이상 필요)")
    panels = [("top_line", "최다 라인 비율 (%, 6종)", True), ("n_actions", "사용한 라운드 행동 수 (96개 중)", False),
              ("placement", "평균 등수 (낮을수록 좋음)", False)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    res = {}
    for ax, (v, name, pct) in zip(axes, panels):
        t = ci_table(df, "ent", v, "seed")
        res[v] = t
        bar_ci(ax, range(len(t)), [t.loc[k] for k in t.index], ALGO_COLOR["ppo"], 0.6, pct=pct)
        ax.set_xticks(range(len(t)), [f"{k:g}" for k in t.index])
        ax.set_xlabel("엔트로피 계수")
        ax.set_ylabel(name)
        ax.set_title(name.split(" (")[0])
    fig.suptitle("PPO 엔트로피 계수별 라인 다양성과 성적 (run별 1000판 값의 시드 평균 ± 95% CI)")
    fig.tight_layout()
    A.save(fig, "fig_ppo_entropy.png")
    rows = [[f"{k:g}", int(res["placement"].loc[k, "n_units"]), fmt(res["top_line"].loc[k], True),
             fmt(res["n_actions"].loc[k]), fmt(res["placement"].loc[k])] for k in res["placement"].index]
    tab = md_table(["엔트로피 계수", "시드", "최다 라인 비율", "라운드 행동 수", "평균 등수"], rows)
    A.save_md("# PPO 엔트로피 계수별 라인 다양성\n\n" + tab, "tab_ppo_entropy.md")
    lo, hi = res["top_line"].index.min(), res["top_line"].index.max()
    body = [tab, f"- 최다 라인 비율, 계수 {hi:g} vs {lo:g}: " + compare(res["top_line"].loc[hi], res["top_line"].loc[lo],
                                                                f"{hi:g}", f"{lo:g}", pct=True),
            f"- 평균 등수, 계수 {hi:g} vs {lo:g}: " + compare(res["placement"].loc[hi], res["placement"].loc[lo],
                                                       f"{hi:g}", f"{lo:g}"),
            "- 3차 파일럿 PPO(계수 0.01)는 단일 라인 100%, 라운드 행동 4개였다(pilot3.md §3)."]
    A.section("추가 3. PPO 엔트로피 계수 (fig_ppo_entropy.png, tab_ppo_entropy.md)", "\n".join(body))


# ------------------------------------------------------------------ 요약
def write_summary(A: Analyzer, verdicts: dict) -> None:
    runs = A.runs
    cond = runs.groupby(["group", "algo", "reward", "lobby"]).size().reset_index(name="n") if len(runs) else runs
    lines = ["# 분석 요약 (scripts/analyze.py 자동 생성 — 해석 문장은 초안)", "",
             f"- 생성: {time.strftime('%Y-%m-%d %H:%M')}, 입력: `{A.runs_dir}` / `{A.eval_dir}`, 그림·표: `{A.out_dir}`",
             "- CI: 평균 ± 95% CI(`tftrl.stats.mean_ci`). 조건에 run(시드)이 2개 이상이면 시드 단위, 1개(봇 포함)면 판 단위. "
             "비교 문장은 두 CI가 겹치면 '차이가 뚜렷하지 않다'로 쓴다.",
             "- run 구성: " + (", ".join(f"{r.group}/{r.algo}/{r.reward}/{r.lobby} ×{r.n}" for r in cond.itertuples())
                               if len(cond) else "없음"), ""]
    if verdicts:
        lines += ["## 판정 초안: 증강에 맞춰 운영을 바꾸는가", ""]
        lines += [f"- {ALGO_KO.get(k, k)}, {aug}: {v}" for (k, aug), v in verdicts.items()]
        lines += ["- 한계: 증강 제시 목록은 로그에 없어 '제시됐지만 고르지 않은' 경우를 볼 수 없다. 경합은 evaluate.py 결정 로그에 없어 scripts/eval_contention.py 결과(<run>__contention.csv)가 있을 때만 분석한다.", ""]
    lines += A.sections
    lines += ["## 생성물", "", ", ".join(A.outputs) or "없음", "", "## 로그 (건너뛴 분석 포함)", ""]
    lines += [f"- {m}" for m in A.logs]
    A.summary_path.parent.mkdir(parents=True, exist_ok=True)
    A.summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--eval", default="results/eval")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--summary", default="results/summary.md")
    args = ap.parse_args(argv)
    setup_style()
    A = Analyzer(Path(args.runs), Path(args.eval), Path(args.out), Path(args.summary))
    agents, bots = A.agents(), A.bots()
    fig_learning_curves(A)
    fig_main_bars(A, agents, bots)
    fig_reward_ablation(A)
    fig_hparams(A)
    tab_lobby_variants(A)
    fig_line_by_augment(A, agents)
    fig_tier_pattern(A, agents)
    fig_free_reroll_line(A, agents, bots)
    fig_dmg_by_items(A, agents, bots)
    fig_commit_round(A, agents)
    fig_lossstreak_by_early_power(A, agents)
    fig_level_timeline(A, agents, bots)
    verdicts = fig_decision_time_conditioning(A, agents)
    fig_contention(A, agents, bots)
    tab_env_iterations(A, agents, verdicts)
    fig_ppo_entropy(A)
    write_summary(A, verdicts)
    print(f"[analyze] {len(A.outputs)}개 생성 → {A.out_dir}, 요약 → {A.summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
