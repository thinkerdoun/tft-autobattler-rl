"""본 실험 분석: 그림(figures/*.png), 표(figures/tab_*.md), 요약(results/summary.md) 생성 (plan Task 12).

    uv run python scripts/analyze.py [--runs runs] [--eval results/eval] [--out figures] [--summary results/summary.md]

입력 규칙 (Task 11 산출물):
- run 디렉터리 `runs/<run>/` (config.json, eval_curve.csv). 그룹 접두어(main, reward, lobby-gen, hp-min, hp-extra, ppo-mf)가
  붙은 run만 쓴다. ppo-mf(확장 B1)는 메인 표·PPO 붕괴 표·tab_ppo_mf.md에만 쓰고 행동 그림에는 넣지 않는다.
  적응형 봇 기준선(bot_adaptive_rv2, bot_adaptive; scripts/intervene.py)은 메인 표·그림과 짝지은 비교 표에만 넣는다. 알고리즘·시드·보상·학습 로비·하이퍼파라미터는 이름이 아니라 config.json에서 읽는다.
  config.json에 total_wall_sec가 없으면(학습 중) 건너뛴다.
- 평가 CSV: 기본 로비 `<eval>/<run>.csv`, 로비 변형 `<eval>/<run>__<lobby>.csv`, 봇 `<eval>/bot_<name>.csv`,
  결정 로그는 같은 이름 + `_decisions.csv` (열 정의는 scripts/evaluate.py docstring).
- 경합 기록(있으면): `<eval>/<run>__contention.csv`, `<eval>/bot_<name>__contention.csv` (scripts/eval_contention.py).
  기본 로비가 아닌 기록은 `<eval>/<run>__<lobby>__contention.csv` (예: `__random__contention.csv`).
- 증강 제시 기록(있으면): `<eval>/<run>__augments.csv`, `<eval>/bot_<name>__augments.csv` (scripts/eval_augments.py).
- 요약 파일에 `<!-- 수동 해석 시작 -->` ~ `<!-- 수동 해석 끝 -->` 블록이 있으면 다시 생성해도 맨 위에 보존한다.

CI 규칙: 모든 수치는 평균 ± 95% CI (`tftrl.stats.mean_ci`). 한 조건에 run(시드)이 2개 이상이면 시드별 값의 CI,
run이 1개(봇, 시드 1개 조건)이면 판 단위 값의 CI. 데이터가 없는 그림은 건너뛰고 로그를 남긴다.
비교 규칙: CI 겹침이 아니라 검정으로 판단한다. 두 조건 비교는 Welch t(시드 평균끼리), 같은 판 집합을 쓰는 정책과 봇은
판별 짝지은 차이(시드별 평균 → 시드 간 t), 차이 vs 0은 일표본 t. p ≥ 0.05는 "효과 없음"이 아니라 "이 표본 수로는
검출되지 않음(검정력 제한)"으로 쓴다. 비교 전체의 다중 비교(Holm) 보정은 tab_stat_tests.md.
연패 운영 지표: PvE 라운드(스테이지 1, x-7)의 연패 선택은 연승·연패와 체력에 영향이 없으므로 PvP 라운드 결정만 센다
(결정 로그 chosen_loss_mode). 모든 라운드 기준 값(evaluate.py n_loss_mode_rounds)은 참고 열로만 둔다.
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

from tftrl.augments import AUGMENTS  # noqa: E402
from tftrl.items import RECIPE, Component  # noqa: E402
from tftrl.stats import holm, mean_ci, one_sample_t, t_pvalue, welch_from_stats  # noqa: E402

GROUPS = ["main", "reward", "lobby-gen", "hp-min", "hp-extra", "ppo-mf", "v2", "v21"]  # v2 = 환경 v2 main 조건(v2_main_*), v21 = 환경 v2.1(v21_main_*)
HP_FIELDS = {"ppo": ["lr", "ent_coef"], "ppo_mf": ["lr", "ent_coef"], "dqn": ["lr", "eps_decay_frac"]}
HP_DEFAULT = {"ppo": {"lr": 3e-4, "ent_coef": 0.01}, "ppo_mf": {"lr": 3e-4, "ent_coef": 0.01},
              "dqn": {"lr": 1e-4, "eps_decay_frac": 0.3}}
LOBBY_VARIANTS = ["reroll", "fourcost", "fasthv", "random"]
LOBBY_KO = {"default": "기본", "reroll": "리롤봇만", "fourcost": "4코봇만", "fasthv": "빠른고밸류봇만", "random": "랜덤 로비"}
LINES = ["reroll", "fourcost", "highvalue"]
LINE_KO = {"reroll": "리롤", "fourcost": "4코", "highvalue": "고밸류"}
BOTS = ["reroll", "fourcost", "highvalue", "fasthv", "random"]
BOT_KO = {"reroll": "리롤봇", "fourcost": "4코봇", "highvalue": "고밸류봇", "fasthv": "빠른고밸류봇", "random": "랜덤봇",
          "adaptive_rv2": "적응형봇(rv2 규칙)", "adaptive": "적응형봇(과제 규칙)"}
# 손으로 짠 적응형 봇 기준선 (scripts/intervene.py가 평가; results/intervention.md §2). 메인 표·그림과 짝지은 비교 표에만 넣는다.
BASELINE_BOTS = ["adaptive_rv2", "adaptive"]
ALGO_KO = {"dqn": "DQN", "ppo": "PPO", "ppo_mf": "PPO-MF"}
REWARD_KO = {"ranker": "랭커식(비대칭)", "symmetric": "대칭 LP", "ranker_centered": "랭커식-평균 제거"}
# 색: dataviz 기본 범주 팔레트 순서. 봇 색 = 그 봇의 라인 색 (라인·봇 일관), 랜덤봇은 회색.
ALGO_COLOR = {"dqn": "#257de0", "ppo": "#f47230", "ppo_mf": "#9b59b6"}
LINE_COLOR = {"reroll": "#00b894", "fourcost": "#f2a600", "highvalue": "#ee7fac"}
BOT_COLOR = {**LINE_COLOR, "fasthv": "#008a17", "random": "#8c8c8c", "adaptive_rv2": "#5b6770", "adaptive": "#9aa5ad"}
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
        sd = float(np.std(vals, ddof=1)) if len(vals) >= 2 else np.nan
        rows.append({"key": k, "mean": m, "half": h, "n_units": len(vals), "n_games": int(n_games.get(k, 0)), "sd": sd})
    return pd.DataFrame(rows, columns=["key", "mean", "half", "n_units", "n_games", "sd"]).set_index("key")


def ci_scalar(df: pd.DataFrame, val: str, unit: str) -> pd.Series:
    t = ci_table(df.assign(_k=0), "_k", val, unit)
    return t.iloc[0] if len(t) else pd.Series({"mean": np.nan, "half": np.nan, "n_units": 0, "n_games": 0, "sd": np.nan})


def fmt(r, pct: bool = False) -> str:
    if r is None or pd.isna(r["mean"]):
        return "—"
    if r["n_units"] < 2:  # CI 없음
        return f"{100 * r['mean']:.1f}% (표본 1)" if pct else f"{r['mean']:.3f} (표본 1)"
    if pct:
        return f"{100 * r['mean']:.1f}% ± {100 * r['half']:.1f}%p"
    return f"{r['mean']:.3f} ± {r['half']:.3f}"


def unit_name(r) -> str:
    """ci_table 행의 CI 단위: 단위 수가 판 수보다 적으면 시드(run) 단위, 같으면 판 단위."""
    return "시드 단위" if r["n_units"] < r["n_games"] else "판 단위"


NOT_DETECTED = "이 표본 수로는 차이가 검출되지 않는다(검정력 제한)"


def compare(a, b, name_a: str, name_b: str, pct: bool = False) -> str:
    """두 추정치를 Welch t검정(요약값: 평균·표준편차·단위 수)으로 비교한 문장. p ≥ 0.05는 '검출되지 않음'으로 쓴다."""
    if a is None or b is None or pd.isna(a["mean"]) or pd.isna(b["mean"]):
        return "비교할 데이터가 없다."
    head = f"{name_a} {fmt(a, pct)} vs {name_b} {fmt(b, pct)}"
    if min(a["n_units"], b["n_units"]) < 2:
        return f"{head} — 표본이 1개뿐이라 차이를 판단하지 않는다."
    ua, ub = unit_name(a), unit_name(b)
    unit = ua if ua == ub else f"{name_a} {ua}, {name_b} {ub} — 단위가 달라 참고용"
    w = welch_from_stats(a["mean"], a["sd"], int(a["n_units"]), b["mean"], b["sd"], int(b["n_units"]))
    if pd.isna(w["p"]):
        return f"{head} — 두 쪽 모두 분산이 0이라 검정하지 않는다."
    k, u = (100, "%p") if pct else (1, "")
    stat = f"차이 {k * w['diff']:+.{1 if pct else 3}f}{u} ± {k * w['half']:.{1 if pct else 3}f}{u}, Welch p = {w['p']:.3f}, {unit}"
    if w["p"] < 0.05:
        hi = name_a if a["mean"] > b["mean"] else name_b
        return f"{head} — {hi} 쪽이 더 높다: {stat}."
    return f"{head} — {NOT_DETECTED}: {stat}."


def sign_text(r, what: str, pct: bool = True) -> str:
    """차이 추정치 r이 0과 구별되는지 (일표본 t, 단위 = r의 CI 단위)."""
    if r is None or pd.isna(r["mean"]):
        return f"{what}: 데이터 없음."
    if r["n_units"] < 2:
        return f"{what} {fmt(r, pct)} (표본 1개, 판단 보류)."
    lo, hi = r["mean"] - r["half"], r["mean"] + r["half"]
    se = r["sd"] / np.sqrt(r["n_units"]) if "sd" in r and r["sd"] > 0 else np.nan
    p = t_pvalue(r["mean"] / se, r["n_units"] - 1) if se == se else np.nan
    ptxt = f", t검정 p = {p:.3f}" if p == p else ""
    verdict = "0보다 크다" if lo > 0 else "0보다 작다" if hi < 0 else "0과 구별되지 않는다(검정력 제한일 수 있음)"
    return f"{what} {fmt(r, pct)} — CI가 {verdict} ({unit_name(r)}{ptxt})."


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
            if (prefix in ("main", "v2", "v21")) != row["is_main"] and prefix != "ppo-mf":  # ppo-mf는 main과 같은 설정의 다른 알고리즘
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

    def mf_agent(self):
        """확장 B1 PPO-MF(행동 출력 분리, main과 같은 설정). 행동 그림에는 넣지 않고 메인 표·PPO 붕괴 표·tab_ppo_mf.md에만 쓴다."""
        return self.ent("ppo_mf", ALGO_KO["ppo_mf"], ALGO_COLOR["ppo_mf"], list(self.select("ppo_mf").run))

    def bots(self, names=BOTS) -> list[Ent]:
        out = []
        for b in names:
            if (self.eval_dir / f"bot_{b}.csv").exists():
                out.append(self.ent(f"bot_{b}", BOT_KO[b], BOT_COLOR[b], [b], is_bot=True))
        return out

    def dec_path(self, run: str, is_bot: bool = False) -> Path:
        return self.eval_dir / f"bot_{run}_decisions.csv" if is_bot else \
            self.eval_path(run).with_name(f"{run}_decisions.csv")

    def decisions(self, e: Ent) -> pd.DataFrame:
        """ROUND 결정만, 결정 시점 보유 증강 플래그·재료 수·선택 지표를 붙여서 (캐시)."""
        if e._dec is not None:
            return e._dec
        frames = []
        for run in e.runs:
            p = self.dec_path(run, e.is_bot)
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


def is_pvp(d: pd.DataFrame) -> pd.Series:
    """PvP 라운드 결정: 스테이지 2 이상, x-7(몬스터전) 제외 (x-4 회전초밥에는 라운드 결정이 없다; lobby.SCHEDULE)."""
    return (d.stage >= 2) & (d["round"] != 7)


def loss_cols(A: "Analyzer", e: Ent) -> pd.DataFrame:
    """add_game_cols + 연패 운영 지표. PvP 기준(주 지표): n_loss_pvp(판당 PvP 연패 라운드), used_loss_pvp(PvP 연패를
    한 번이라도 쓴 판). 참고(모든 라운드, PvE 포함): n_loss_mode_rounds, used_loss. n_loss_pve = PvE 라운드 연패 선택 수.
    결정 로그가 없는 run의 PvP 열은 NaN."""
    frames = []
    for run in e.runs:
        d = A.read(A.dec_path(run, e.is_bot))
        if d is None:
            continue
        r = d[d.phase == "ROUND"]
        lm = r.chosen_loss_mode == 1
        pvp = is_pvp(r)
        frames.append(pd.DataFrame({"run": run,
                                    "n_loss_pvp": (lm & pvp).groupby(r.game).sum(),
                                    "n_loss_pve": (lm & ~pvp).groupby(r.game).sum()}).rename_axis("game").reset_index())
    g = add_game_cols(e.games)
    if not frames:
        return g.assign(n_loss_pvp=np.nan, n_loss_pve=np.nan, used_loss_pvp=np.nan)
    g = g.merge(pd.concat(frames, ignore_index=True), on=["run", "game"], how="left")
    have = g.run.isin([f.run.iloc[0] for f in frames if len(f)])
    for c in ["n_loss_pvp", "n_loss_pve"]:
        g[c] = g[c].where(~have | g[c].notna(), 0.0).astype(float)
    g["used_loss_pvp"] = (g.n_loss_pvp > 0).astype(float).where(g.n_loss_pvp.notna())
    return g


MAIN_METRICS = [("placement", "평균 등수", False), ("top4", "4등 이내 비율", True),
                ("win", "1등 비율", True), ("bot2", "7·8등 비율", True)]


def ent_metric(e: Ent, val: str):
    return ci_scalar(add_game_cols(e.games), val, e.unit)


def pct_yerr(m, h, pct: bool):
    """CI 반폭 → errorbar yerr. 비율(%)이면 가능한 범위 [0, 100]에서 자른 비대칭 막대 (시드 간 분산이 큰 PPO에서
    CI가 0% 아래·100% 위로 나가는 것을 막는다; 수치 표의 CI는 자르지 않는다)."""
    m, h = np.asarray(m, dtype=float), np.nan_to_num(np.asarray(h, dtype=float))
    if not pct:
        return h
    return np.vstack([np.clip(np.minimum(h, m), 0, None), np.clip(np.minimum(h, 100 - m), 0, None)])


def bar_ci(ax, x, rows, color, width=0.8, label=None, pct=False):
    m = np.array([r["mean"] if r is not None else np.nan for r in rows], dtype=float)
    h = np.array([r["half"] if r is not None else 0 for r in rows], dtype=float)
    k = 100 if pct else 1
    ax.bar(x, m * k, width, yerr=pct_yerr(m * k, h * k, pct), color=color, label=label, capsize=3,
           edgecolor="white", linewidth=1, error_kw={"elinewidth": 1})


SEED_DOT = {"s": 14, "color": "#222222", "edgecolor": "white", "linewidths": 0.5, "zorder": 4}


def seed_dots(ax, x, vals, width=0.8, pct=False, label=None) -> None:
    """시드(run)별 값을 막대 위에 점으로 (값이 2개 이상일 때만). 시드 간 분산(특히 PPO)을 숨기지 않기 위함."""
    v = np.asarray([x_ for x_ in vals if not pd.isna(x_)], dtype=float) * (100 if pct else 1)
    if len(v) < 2:
        return
    ax.scatter(x + np.linspace(-width / 4, width / 4, len(v)), v, label=label, **SEED_DOT)


def per_run(df: pd.DataFrame, val: str, mask=None) -> list[float]:
    """run별 평균 (mask가 있으면 그 판·결정만)."""
    d = df if mask is None else df[mask]
    return d.groupby("run")[val].mean().tolist()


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
        for cv in curves:  # 시드별 곡선 (얇은 선)
            ax.plot(cv.step / 1e6, cv.mean_placement, color=ALGO_COLOR[algo], lw=0.8, alpha=0.35)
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
    ax.set_title("학습 곡선: 체크포인트 평가 평균 등수 (굵은 선 = 시드 평균 ± 95% CI, 얇은 선 = 시드별)", fontsize=10)
    ax.legend()
    A.save(fig, "fig_learning_curves.png")
    A.section("학습 곡선 (fig_learning_curves.png)", "\n".join(body))


# ------------------------------------------------------------------ 2. 메인 막대 + 표
def fig_main_bars(A: Analyzer, agents: list[Ent], bots: list[Ent]) -> None:
    ents = agents + bots
    if not agents:
        return A.skip("fig_main_bars", "main 조건 평가 CSV 없음")
    res = {e.key: {v: ent_metric(e, v) for v, _, _ in MAIN_METRICS} for e in ents}
    # 그림에서는 랜덤봇(7.7등, 7·8등 96%)을 빼서 축이 눌리지 않게 한다 (표에는 남김).
    shown = [e for e in ents if e.key != "bot_random"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4))
    x = np.arange(len(shown))
    for ax, (v, name, pct) in zip(axes, MAIN_METRICS):
        for i, e in enumerate(shown):
            r = res[e.key][v]
            bar_ci(ax, [i], [r], e.color, pct=pct)
            if not e.is_bot:
                seed_dots(ax, i, per_run(add_game_cols(e.games), v), pct=pct,
                          label="시드별 값" if i == 0 and v == "placement" else None)
            k = 100 if pct else 1
            top = r["mean"] * k + (r["half"] * k if r["n_units"] >= 2 else 0)
            if e.unit == "seed":
                top = max(top, max(per_run(add_game_cols(e.games), v)) * k)
            ax.text(i, top + (0.08 if not pct else 1.0), f"{r['mean'] * k:.2f}" if not pct else f"{r['mean'] * k:.0f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, [e.label for e in shown], rotation=40, ha="right")
        ax.set_ylabel(name + (" (%)" if pct else " (1 = 최고, 낮을수록 좋음)"))
        ax.set_title(name)
        if v == "placement":
            ax.axhline(4.5, color="#8c8c8c", ls="--", lw=1, label="로비 평균 4.5")
            ax.set_ylim(1, 6.6)
            ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("기본 로비 1000판 평가: 학습 정책 vs 규칙 봇 (에이전트: 시드 평균 ± 95% CI와 시드별 점, "
                 "봇: 판 단위 CI; 적응형봇 = 손으로 짠 적응 규칙; 랜덤봇 7.71등은 표에만)", fontsize=11)
    fig.tight_layout()
    A.save(fig, "fig_main_bars.png")
    rows = [[e.label, f"{len(e.runs)} run / {len(e.games)}판"] +
            [fmt(res[e.key][v], pct) for v, _, pct in MAIN_METRICS] for e in ents]
    tab = md_table(["정책", "표본", "평균 등수", "4등 이내", "1등", "7·8등"], rows)
    A.save_md("# 메인 결과 (기본 로비)\n\n" + tab, "tab_main.md")
    body = [tab]
    if "dqn" in res and "ppo" in res:
        body.append("- 평균 등수: " + compare(res["dqn"]["placement"], res["ppo"]["placement"], "DQN", "PPO"))
        body.append("- 1등 비율: " + compare(res["dqn"]["win"], res["ppo"]["win"], "DQN", "PPO", pct=True))
    if "ppo_mf" in res:
        for k in ["ppo", "dqn"]:
            if k in res:
                body.append(f"- 평균 등수(확장 B1): " + compare(res["ppo_mf"]["placement"], res[k]["placement"], "PPO-MF",
                                                          ALGO_KO[k]) + " 짝지은 비교는 tab_ppo_mf.md.")
    if bots:
        good_bots = [b for b in bots if b.key != "bot_random" and b.runs[0] not in BASELINE_BOTS] or bots
        best_bot = min(good_bots, key=lambda b: res[b.key]["placement"]["mean"])
        best_ag = min(agents, key=lambda a: res[a.key]["placement"]["mean"])
        body.append("- 가장 좋은 학습 정책 vs 가장 강한 봇 (평균 등수): " + compare(
            res[best_ag.key]["placement"], res[best_bot.key]["placement"], best_ag.label, best_bot.label)
            + " 봇 CI는 판 단위라 이 Welch 비교는 참고용이고, 주 검정은 같은 판 짝지은 비교(tab_stat_tests.md)다.")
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
    loss_vals = ["used_loss_pvp", "n_loss_pvp", "used_loss", "n_loss_mode_rounds"]
    for i, e in enumerate(ents):
        g = loss_cols(A, e)
        dist = []
        for p in range(1, 9):
            dist.append(ci_scalar(g.assign(_p=(g.placement == p).astype(float)), "_p", e.unit))
        bar_ci(axes[0], np.arange(1, 9) + (i - (len(ents) - 1) / 2) * w, dist, e.color, w, e.label, pct=True)
        res[e.key] = {v: ci_scalar(g, v, e.unit) for v in ["placement", "win", "bot2"] + loss_vals}
        bar_ci(axes[1], [i], [res[e.key]["bot2"]], e.color, pct=True)
        bar_ci(axes[2], [i], [res[e.key]["used_loss_pvp"]], e.color, pct=True)
        seed_dots(axes[1], i, per_run(g, "bot2"), pct=True, label="시드별 값" if i == 0 else None)
        seed_dots(axes[2], i, per_run(g, "used_loss_pvp"), pct=True)
    axes[0].set_xticks(range(1, 9), [f"{p}등" for p in range(1, 9)])
    axes[0].set_ylabel("판 비율 (%)")
    axes[0].set_title("순위 분포")
    axes[0].legend()
    for ax, t in [(axes[1], "7·8등 비율 (%)"), (axes[2], "PvP 연패 운영을 쓴 판 비율 (%)")]:
        ax.set_xticks(range(len(ents)), [e.label for e in ents], rotation=20)
        ax.set_ylabel(t)
        ax.set_title(t.split(" (")[0])
    axes[1].legend(fontsize=7)
    axes[2].set_ylim(0, 105)
    fig.suptitle(f"보상 비교 ({ALGO_KO[algo]}, 기본 로비 1000판, 시드 평균 ± 95% CI, 점 = 시드별 값)")
    fig.tight_layout()
    A.save(fig, "fig_reward_ablation.png")
    r, s = res[ents[0].key], res[ents[1].key]
    rows = [[e.label, len(e.runs)] + [fmt(res[e.key][v], v in ("win", "bot2", "used_loss", "used_loss_pvp"))
                                       for v in ["placement", "win", "bot2"] + loss_vals]
            for e in ents]
    body = [md_table(["보상", "시드", "평균 등수", "1등", "7·8등", "PvP 연패 사용 판", "PvP 판당 연패 라운드",
                      "(참고) 모든 라운드 연패 사용 판", "(참고) 모든 라운드 판당 연패"], rows),
            "CI: 시드 단위(시드별 1000판 평균의 95% CI). 연패 운영은 PvP 라운드 결정 기준, 참고 열은 PvE 라운드 포함.",
            "",
            f"- 7·8등 비율: " + compare(r["bot2"], s["bot2"], ents[0].label, ents[1].label, pct=True),
            f"- 1등 비율: " + compare(r["win"], s["win"], ents[0].label, ents[1].label, pct=True),
            f"- PvP 연패 운영 사용: " + compare(r["used_loss_pvp"], s["used_loss_pvp"], ents[0].label, ents[1].label,
                                          pct=True),
            "- 예상(spec §7.3): 비대칭 보상이 하위권 손실을 키워 7·8등 회피·연패 운영을 늘린다. 판단은 Welch t(시드 평균)로 하고, "
            "검출되지 않은 차이는 '효과 없음'이 아니라 검정력 제한으로 읽는다(tab_stat_tests.md)."]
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
            seeds = per_run(e.games, "placement")
            seed_dots(ax, i, seeds)
            ax.text(i, max([r["mean"] + r["half"]] + seeds) + 0.05, f"{r['mean']:.2f}", ha="center", va="bottom",
                    fontsize=8)
        ax.set_ylim(1, None)
        ax.set_xticks(range(len(rows)), [f"{v:g}" + (" (기본)" if np.isclose(v, HP_DEFAULT[algo][f]) else "")
                                          for v, _, _ in rows])
        ax.set_xlabel(name)
        ax.set_ylabel("평균 등수 (낮을수록 좋음)")
        ax.axhline(4.5, color="#8c8c8c", ls="--", lw=1)
        ax.set_title(name)
        default = next((r for v, _, r in rows if np.isclose(v, HP_DEFAULT[algo][f])), None)
        cells = ", ".join(f"{v:g}: {fmt(r)} (시드 {len(e.runs)})"
                          for v, e, r in rows)
        line = f"- {name} — {cells}."
        for v, _, r in rows:
            if default is not None and not np.isclose(v, HP_DEFAULT[algo][f]):
                line += f"\n  - {v:g} vs 기본: " + compare(r, default, f"{v:g}", "기본")
        body.append(line)
    fig.suptitle("하이퍼파라미터별 최종 평균 등수 (기본 로비 1000판, 시드 평균 ± 95% CI, 점 = 시드별 값)")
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
                gv = g.assign(_v=(g.final_line == line).astype(float))
                t = ci_table(gv, "_t", "_v", e.unit)
                bar_ci(ax, np.arange(3) + (j - 1) * 0.27, [t.loc[l] if l in t.index else None for l in labels],
                       LINE_COLOR[line], 0.27, LINE_KO[line], pct=True)
                for i, l in enumerate(labels):
                    seed_dots(ax, i + (j - 1) * 0.27, per_run(gv, "_v", gv._t == l), 0.27, pct=True,
                              label="시드별 값" if (i, j) == (0, 0) and e.unit == "seed" else None)
                if line == "reroll":
                    body.append(f"- {e.label}, {name} 상위 vs 하위 3분위의 리롤 라인 비율: "
                                + compare(t.loc["상위"], t.loc["하위"], "상위", "하위", pct=True))
            ax.set_xticks(range(3), [f"{l} 1/3" for l in labels])
            ax.set_xlabel(name + " 3분위")
            ax.set_ylabel("최종 라인 비율 (%)")
            ax.set_title(f"{e.label}: {name}별 최종 라인")
            ax.set_ylim(0, 125)
            ax.set_yticks(range(0, 101, 20))
            ax.legend(ncol=4, fontsize=7, loc="upper center")
    fig.suptitle("증강 성격별 최종 라인 분포 (시드 평균 ± 95% CI, 점 = 시드별 값; 시드마다 한 라인에 고정된 정책은 점이 0%·100%에 모인다)",
                 fontsize=10)
    fig.tight_layout()
    A.save(fig, "fig_line_by_augment.png")
    A.section("증강 성격별 최종 라인 (fig_line_by_augment.png)", "\n".join(body))


def fig_tier_pattern(A: Analyzer, agents: list[Ent]) -> None:
    if not agents:
        return A.skip("fig_tier_pattern", "에이전트 평가 없음")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    panels = [("win", "1등 비율 (%)"), ("bot2", "7·8등 비율 (%)"), ("used_loss_pvp", "PvP 연패 운영을 쓴 판 비율 (%)"),
              ("allin", "올인 리롤(전부) 라운드 비율 (%)")]
    body = []
    for k, e in enumerate(agents):
        g = loss_cols(A, e)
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
            ax.errorbar(t.index + off, 100 * t["mean"], yerr=pct_yerr(100 * t["mean"], 100 * t["half"], True),
                        color=e.color, marker="o", capsize=3, label=e.label)
            ax.set_xlabel("증강 등급 합 (실버 0 · 골드 1 · 프리즘 2)")
            ax.set_ylabel(name)
            ax.set_title(name.split(" (")[0])
        band = {v: ci_table(g, "_band", v, e.unit) for v in ["win", "bot2", "used_loss_pvp"]}
        get = lambda v, b: band[v].loc[b] if b in band[v].index else None  # noqa: E731
        body.append(f"- {e.label} 1등 비율, 등급 합 ≥3 vs ≤1: " + compare(get("win", "high"), get("win", "low"),
                                                                     "≥3", "≤1", pct=True))
        body.append(f"- {e.label} 7·8등 비율, 등급 합 ≤1 vs ≥3: " + compare(get("bot2", "low"), get("bot2", "high"),
                                                                       "≤1", "≥3", pct=True))
        body.append(f"- {e.label} PvP 연패 운영 사용, 등급 합 ≤1 vs ≥3: " + compare(
            get("used_loss_pvp", "low"), get("used_loss_pvp", "high"), "≤1", "≥3", pct=True))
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
            for dx, k in [(-0.2, 0), (0.2, 1)]:
                seed_dots(ax, i + dx, per_run(g, "is_reroll", g.got_free_reroll_aug == k), 0.38, pct=True)
        if not e.is_bot:
            body.append(f"- {e.label} 리롤 라인 비율, 리롤 뭉치 보유 vs 미보유: "
                        + compare(rows[1], rows[0], "보유", "미보유", pct=True)
                        + (f" (보유 {int(rows[1]['n_games'])}판)" if rows[1] is not None else ""))
    ax.set_xticks(range(len(ents)), [e.label for e in ents], rotation=20)
    ax.set_ylabel("최종 리롤 라인 비율 (%)")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(facecolor="#bbbbbb", label="리롤 뭉치 미보유"),
                       Patch(facecolor="#bbbbbb", hatch="///", label="리롤 뭉치 보유"),
                       Line2D([], [], marker="o", ls="", color=SEED_DOT["color"], markersize=4, label="시드별 값")],
              fontsize=8, loc="upper right")
    ax.set_ylim(0, 105)
    ax.set_title("리롤 뭉치 보유 여부별 최종 리롤 라인 선택률 (최종 보유 기준, 시드 평균 ± 95% CI)")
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
        if e.is_bot:
            ax.errorbar(t.index + (k - len(ents) / 2) * 0.06, 100 * t["mean"],
                        yerr=pct_yerr(100 * t["mean"], 100 * t["half"], True), color=e.color, marker="s", ls=":",
                        lw=1.2, markersize=4, capsize=2, label=e.label)
        else:
            # 에이전트: 굵은 선 = 시드 평균, 얇은 선 = 시드별 (시드마다 캐리 유형이 고정된 정책은 0%/100% 수평선)
            ax.plot(t.index, 100 * t["mean"], color=e.color, marker="o", lw=2.5, label=f"{e.label} (시드 평균)")
            for run, gr in g.groupby("run"):
                s = gr.groupby("_d").is_ad.agg(["mean", "size"])
                s = s[s["size"] >= 20]
                ax.plot(s.index, 100 * s["mean"], color=e.color, lw=0.8, alpha=0.45)
        if not e.is_bot:
            g["_side"] = np.where(g._d >= 2, "ad", np.where(g._d <= -2, "ap", "mid"))
            s = ci_table(g, "_side", "is_ad", e.unit)
            if {"ad", "ap"} <= set(s.index):
                body.append(f"- {e.label} AD 캐리 비율, AD 재료 2개 이상 많음 vs AP 재료 2개 이상 많음: "
                            + compare(s.loc["ad"], s.loc["ap"], "AD 우세", "AP 우세", pct=True))
    ax.set_xlabel("최종 보유 AD 재료 - AP 재료 (±4에서 자름)")
    ax.set_ylabel("AD 캐리 선택 비율 (%)")
    ax.set_title("보유 재료 균형별 AD 캐리 선택 (최종 상태, 판 20개 이상 칸만)\n"
                 "에이전트: 굵은 선 = 시드 평균, 얇은 선 = 시드별 / 봇: 점선 ± 판 단위 95% CI", fontsize=10)
    ax.set_ylim(-3, 103)
    ax.legend(fontsize=8, loc="upper left")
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
            ax.fill_between(range(len(order)), np.clip(m - h, 0, 100), np.clip(m + h, 0, 100), color=LINE_COLOR[line],
                            alpha=0.2, lw=0)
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
    body, trows = [], []
    for k, e in enumerate(agents):
        g = loss_cols(A, e)
        # 연패 운영 사용 요약 (PvP 기준 vs 모든 라운드 참고)
        tot = g.groupby("run")[["n_loss_pvp", "n_loss_pve"]].sum()
        share = (tot.n_loss_pve / (tot.n_loss_pvp + tot.n_loss_pve)).dropna()
        share_r = ci_scalar(pd.DataFrame({"run": share.index, "game": 0, "v": share.values}), "v",
                            "seed" if len(share) >= 2 else "game")
        trows.append([e.label, len(e.runs), fmt(share_r, True), fmt(ci_scalar(g, "used_loss_pvp", e.unit), True),
                      fmt(ci_scalar(g, "n_loss_pvp", e.unit)), fmt(ci_scalar(g, "used_loss", e.unit), True),
                      fmt(ci_scalar(g, "n_loss_mode_rounds", e.unit))])
        g = g.dropna(subset=["early_power_pct"])
        g["_q"] = tercile(g.early_power_pct, labels)
        off = (k - (len(agents) - 1) / 2) * 0.35
        for ax, v, name in [(axes[0], "n_loss_pvp", "판당 PvP 연패 운영 라운드 수"),
                            (axes[1], "placement", "평균 등수 (낮을수록 좋음)")]:
            t = ci_table(g, "_q", v, e.unit)
            bar_ci(ax, np.arange(4) + off, [t.loc[l] for l in labels], e.color, 0.35, e.label)
            for i, l in enumerate(labels):
                seed_dots(ax, i + off, per_run(g, v, g._q == l), 0.35,
                          label="시드별 값" if (i, k) == (0, 0) and v == "placement" and e.unit == "seed" else None)
            ax.set_xticks(range(4), labels)
            ax.set_xlabel("2-1 시점 보드 파워 백분위 4분위")
            ax.set_ylabel(name)
        lr = ci_table(g, "_q", "n_loss_pvp", e.unit)
        lr_all = ci_table(g, "_q", "n_loss_mode_rounds", e.unit)
        b2 = ci_table(g, "_q", "bot2", e.unit)
        body.append(f"- {e.label} PvP 연패 운영 라운드, 초반 약함(1분위) vs 강함(4분위): "
                    + compare(lr.loc[labels[0]], lr.loc[labels[3]], "1분위", "4분위"))
        per = g.groupby(["run", "_q"], observed=True).n_loss_pvp.mean().unstack()
        diffs = (per[labels[0]] - per[labels[3]]).dropna() if len(per) else pd.Series(dtype=float)
        if len(diffs) >= 2 and diffs.std() > 0:
            r = one_sample_t(diffs)
            body.append(f"  - 시드 안에서 짝지은 차이(1분위 − 4분위): {r['mean']:+.3f} ± {r['half']:.3f}라운드 "
                        f"(시드 단위, t({r['df']}) p = {r['p']:.3f}, 양수 {int((diffs > 0).sum())}/{len(diffs)} 시드).")
        body.append(f"  - (참고, PvE 포함 모든 라운드) 1분위 {fmt(lr_all.loc[labels[0]])} vs 4분위 {fmt(lr_all.loc[labels[3]])}.")
        body.append(f"- {e.label} 1분위 판의 7·8등 비율 {fmt(b2.loc[labels[0]], True)} "
                    f"(4분위 {fmt(b2.loc[labels[3]], True)}).")
    axes[0].set_title("초반 파워별 PvP 연패 운영 사용")
    axes[1].set_title("초반 파워별 평균 등수")
    axes[1].set_ylim(1, None)
    axes[0].legend()
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("초반 파워 4분위별 PvP 연패 운영과 성적 — '망한 판 6등 사수' 검증 (시드 평균 ± 95% CI, 점 = 시드별 값; "
                 "PvE 라운드 연패 선택 제외)", fontsize=11)
    fig.tight_layout()
    A.save(fig, "fig_lossstreak_by_early_power.png")
    tab = md_table(["정책", "시드", "연패 선택 중 PvE 라운드 비중", "PvP 연패 사용 판", "PvP 판당 연패 라운드",
                    "(참고) 모든 라운드 사용 판", "(참고) 모든 라운드 판당"], trows)
    A.save_md("# 연패 운영: PvP 라운드 기준 재계산\n\nPvE 라운드(1-2~1-4, x-7)에서 연패 운영을 켜면 연승·연패와 체력은 "
              "바뀌지 않고 몬스터전 승률만 떨어진다(combat.resolve_pve). 그래서 주 지표는 PvP 라운드 결정만 센다. "
              "CI: 시드 단위(시드별 값의 95% CI).\n\n" + tab, "tab_loss_streak.md")
    A.section("초반 파워와 연패 운영 (fig_lossstreak_by_early_power.png, tab_loss_streak.md)",
              tab + "\n" + "\n".join(body))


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
    """이중차분 판정. 획득 전 초과분이 0과 구별되지 않아도 '0'으로 읽지 않는다(검정력 제한, 선택 편향 가능)."""
    pre, jump = s["before"]["excess"], s["jump"]
    if s["n_games"] < 20:
        return "표본 부족(획득 판 20개 미만)으로 판단 보류."
    if sig_pos(pre) and sig_pos(jump):
        if jump["mean"] >= 2 * pre["mean"]:
            return (f"획득 전에도 선행 경향(+{100 * pre['mean']:.0f}%p)이 있지만, 획득 후 추가 상승(+{100 * jump['mean']:.0f}%p)이 "
                    "더 크다 → 주로 증강→라인이고, 라인→증강(선택 편향)도 섞여 있다.")
        return "획득 전부터 리롤 비율이 미획득 판보다 높았고, 획득 후 더 올랐다 → 양방향(라인→증강 선택과 증강→라인 전환이 섞임)."
    if sig_pos(pre):
        return "획득 전부터 리롤 비율이 미획득 판보다 높았고 획득 후 상승은 검출되지 않았다 → 라인을 먼저 정하고 그에 맞는 증강을 고른 경향(역인과)."
    if sig_pos(jump):
        if pre is not None and pre["mean"] > 0:
            return (f"획득 후 변화(이중차분 +{100 * jump['mean']:.0f}%p)가 획득 전 경향(+{100 * pre['mean']:.0f}%p, 이 표본으로는 "
                    "0과 구별되지 않지만 0이라는 근거도 아님)보다 크다 → 증강→라인 방향이 주된 설명이지만, 그 증강을 고른 판의 "
                    "선택 편향(라인→증강)이 일부 섞여 있다.")
        return ("획득 전 초과분은 0 이하이고 획득 후 리롤 비율이 올랐다 → 증강을 보고 라인을 바꾼 것으로 읽힌다"
                "(관찰 자료라 선택 편향은 배제하지 못함).")
    return "획득 전후 모두 차이가 검출되지 않았다 → 이 증강에 따른 라인 전환 근거 없음(검정력 제한)."


MIN_EVENT_GAMES = 20  # 시드 단위 CI에 넣을 run의 최소 획득 판 수 (예: 증강을 2판만 고른 시드는 노이즈만 더한다)


def mat_pair_diff(sub: pd.DataFrame, min_n: int = 20) -> pd.DataFrame:
    """run별 (AP≥2×AD 구간 AP 캐리 비율) − (AD≥2×AP 구간 AP 캐리 비율). 두 구간 모두 결정 min_n개 이상인 run만."""
    out = []
    for run, g in sub.groupby("run"):
        s = g.groupby("mat_bin").is_ap.agg(["mean", "size"])
        if all(b in s.index and s.loc[b, "size"] >= min_n for b in (MAT_BINS[0], MAT_BINS[4])):
            out.append({"run": run, "game": 0, "ap_hi": s.loc[MAT_BINS[4], "mean"], "ad_hi": s.loc[MAT_BINS[0], "mean"],
                        "diff": s.loc[MAT_BINS[4], "mean"] - s.loc[MAT_BINS[0], "mean"]})
    return pd.DataFrame(out, columns=["run", "game", "ap_hi", "ad_hi", "diff"])


def fig_decision_time_conditioning(A: Analyzer, agents: list[Ent]) -> dict:
    ents = [e for e in agents if len(A.decisions(e))]
    if not ents:
        A.skip("fig_decision_time_conditioning", "에이전트 결정 로그 없음")
        return {}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    rows, body, verdicts, seed_rows = [], [], {}, []
    for k, e in enumerate(ents):
        d = A.decisions(e)
        off = (k - (len(ents) - 1) / 2) * 0.12
        for ax, (flag, aug) in zip(axes[:2], AUG_FLAGS.items()):
            a = event_study(d, flag)
            n_by_run = a[["run", "game"]].drop_duplicates().groupby("run").size() if len(a) else pd.Series(dtype=int)
            pre_seed = []  # (run, 획득 전 초과분 시드별 판 단위 추정치)
            for run in e.runs:  # 시드별 이중차분 (판 단위 CI)
                ar = a[a.run == run] if len(a) else a
                if len(ar) == 0:
                    seed_rows.append([e.label, aug, run, 0] + ["—"] * 3)
                    continue
                sr = event_summary(ar, "game")
                if sr["n_games"] >= MIN_EVENT_GAMES:
                    pre_seed.append(sr["before"]["excess"])
                seed_rows.append([e.label, aug, run, sr["n_games"], fmt(sr["after"]["is_reroll"], True),
                                  fmt(sr["before"]["excess"], True), fmt(sr["jump"], True)])
            small = [r for r in e.runs if n_by_run.get(r, 0) < MIN_EVENT_GAMES]
            if small and e.unit == "seed":
                A.log(f"{e.label}, {aug}: 획득 판 {MIN_EVENT_GAMES}개 미만 run 제외(시드 CI) — "
                      + ", ".join(f"{r}({int(n_by_run.get(r, 0))}판)" for r in small))
                a = a[~a.run.isin(small)] if len(a) else a
            if a.empty:
                rows.append([e.label, aug, 0, 0] + ["—"] * 6)
                continue
            t = ci_table(a, "rel", "is_reroll", e.unit)
            b = ci_table(a, "rel", "base", e.unit)
            ax.errorbar(t.index + off, 100 * t["mean"], yerr=pct_yerr(100 * t["mean"], 100 * t["half"], True),
                        color=e.color, marker="o", capsize=3, elinewidth=1,
                        ecolor=matplotlib.colors.to_rgba(e.color, 0.45), label=f"{e.label}: 획득한 판")
            ax.plot(b.index + off, 100 * b["mean"], color=e.color, ls="--", lw=1.3, label=f"{e.label}: 같은 라운드 미획득 판")
            s = event_summary(a, e.unit)
            n_runs = a.run.nunique()
            verdicts[(e.key, aug)] = judge_event(s)
            rows.append([e.label, aug, n_runs, s["n_games"], fmt(s["before"]["is_reroll"], True),
                         fmt(s["before"]["base"], True), fmt(s["after"]["is_reroll"], True),
                         fmt(s["after"]["base"], True), fmt(s["before"]["excess"], True), fmt(s["jump"], True)])
            body.append(f"- {e.label}, {aug}: 시드 {n_runs}개, 획득 판 {s['n_games']}개. 획득 전 3결정 리롤 라인 "
                        f"{fmt(s['before']['is_reroll'], True)} (같은 라운드 미획득 판 {fmt(s['before']['base'], True)}), "
                        f"획득 후 3결정 {fmt(s['after']['is_reroll'], True)} (미획득 {fmt(s['after']['base'], True)}). "
                        + sign_text(s["before"]["excess"], "획득 전 초과분") + " "
                        + sign_text(s["jump"], "이중차분(후 초과 - 전 초과)")
                        + (f" 획득 전 초과분 시드별(판 단위): 양수 {sum(r['mean'] > 0 for r in pre_seed)}/{len(pre_seed)}, "
                           f"판 단위 CI가 0보다 큰 시드 {sum(sig_pos(r) for r in pre_seed)}/{len(pre_seed)}."
                           if pre_seed else "")
                        + f" **판정: {verdicts[(e.key, aug)]}**")
        # 재료 구간별 AP 캐리 선택. 비교는 시드 안에서 짝지은 차이(AP 우세 구간 − AD 우세 구간)의 시드 CI.
        for sub, name, ls in [(d[d.stage >= 2], "2-1 이후 전체 결정", "-"),
                              (d[(d.stage == 2) & d["round"].isin([1, 2, 3])], "첫 회전초밥 전(2-1~2-3)", ":")]:
            sub = sub.dropna(subset=["mat_bin"])
            t = ci_table(sub, "mat_bin", "is_ap", e.unit).reindex(MAT_BINS)
            t = t.where(t.n_games >= 20)
            axes[2].errorbar(np.arange(5) + off, 100 * t["mean"],
                             yerr=pct_yerr(100 * t["mean"], 100 * t["half"], True), color=e.color,
                             marker="o", ls=ls, capsize=3, elinewidth=1,
                             ecolor=matplotlib.colors.to_rgba(e.color, 0.45), label=f"{e.label}: {name}")
            pdiff = mat_pair_diff(sub)
            if len(pdiff):
                r = ci_scalar(pdiff, "diff", "seed" if len(pdiff) >= 2 else "game")
                n_pos = int((pdiff["diff"] > 0).sum())
                body.append(f"- {e.label} AP 캐리 선택, {name}: 시드별 (AP≥2×AD 구간 − AD≥2×AP 구간) 차이 "
                            + sign_text(r, "평균") + f" 시드 {len(pdiff)}개 중 {n_pos}개에서 양수.")
                for p in pdiff.itertuples():
                    seed_rows.append([e.label, f"재료: {name}", p.run, "—", f"AP우세 {100 * p.ap_hi:.0f}%",
                                      f"AD우세 {100 * p.ad_hi:.0f}%", f"차이 {100 * p.diff:+.0f}%p"])
    for ax, aug in zip(axes[:2], AUG_FLAGS.values()):
        ax.axvline(-0.5, color="#8c8c8c", lw=1)
        ax.set_xlabel(f"'{aug}' 획득 기준 상대 라운드 결정 (0 = 처음 보유한 결정)")
        ax.set_ylabel("리롤 라인 선택 비율 (%)")
        ax.set_title(f"{aug} 획득 전후 리롤 라인 선택")
        ax.set_ylim(0, 125)
        ax.set_yticks(range(0, 101, 20))
        ax.legend(fontsize=7, ncol=2, loc="upper center")
    axes[2].set_xticks(range(5), MAT_BINS)
    axes[2].set_xlabel("결정 시점 보유 재료 (완성템 안 재료 포함)")
    axes[2].set_ylabel("AP 캐리 선택 비율 (%)")
    axes[2].set_title("결정 시점 재료 균형별 AP 캐리 선택")
    axes[2].set_ylim(0, 125)
    axes[2].set_yticks(range(0, 101, 20))
    axes[2].legend(fontsize=7, ncol=2, loc="upper center")
    fig.suptitle(f"결정 시점 기준 조건부 행동 (라운드 결정 단위, 판 20개 이상 칸만, 시드 평균 ± 95% CI; "
                 f"증강 패널은 획득 판 {MIN_EVENT_GAMES}개 이상인 시드만)", fontsize=11)
    fig.tight_layout()
    A.save(fig, "fig_decision_time_conditioning.png")
    A.save_md("# 결정 시점 조건부 분석: 시드별 값\n\n"
              "증강 행: 획득 판 수, 획득 후 3결정 리롤 라인 비율, 획득 전 초과분, 이중차분 (모두 그 run의 판 단위 95% CI). "
              "재료 행: 그 구간에서 AP≥2×AD일 때와 AD≥2×AP일 때의 AP 캐리 선택 비율과 차이(결정 20개 이상인 구간만).\n\n"
              + md_table(["정책", "항목", "run", "획득 판", "획득 후 리롤 / AP 우세", "획득 전 초과분 / AD 우세",
                          "이중차분 / 차이"], seed_rows), "tab_decision_time_seeds.md")
    tab = md_table(["정책", "증강", "시드", "획득 판", "획득 전 리롤", "(미획득 같은 라운드)", "획득 후 리롤",
                    "(미획득 같은 라운드)", "획득 전 초과분", "이중차분 (후 초과 - 전 초과)"], rows)
    A.save_md("# 결정 시점 기준 조건부 분석\n\n"
              "획득 전 = 그 증강을 처음 보유한 라운드 결정 직전 3개, 획득 후 = 그 결정부터 3개. "
              "괄호 = 같은 run에서 그 증강을 끝내 얻지 못한 판들의 같은 (스테이지, 라운드) 리롤 라인 비율. "
              "초과분 = 획득 판 − 미획득 판. 이중차분 = 획득 후 초과분 − 획득 전 초과분(라운드 추세 제거). "
              f"판 단위로 평균한 뒤 CI(시드 ≥2이면 시드 단위; 획득 판이 {MIN_EVENT_GAMES}개 미만인 시드는 제외 — 이 제외 규칙은 "
              "본 실험 결과를 본 뒤 정한 사후 규칙이다. 시드별 값(판 단위 CI)은 tab_decision_time_seeds.md).\n\n" + tab,
              "tab_decision_time.md")
    body.insert(0, "증강: 획득 직전·직후 라운드 결정을 같은 라운드의 미획득 판과 비교한다. 획득 전부터 리롤이 많으면 "
                   "'라인을 먼저 정하고 증강을 골랐다'(역인과), 획득 후에 더 늘면 '증강을 보고 라인을 바꿨다'로 읽는다. "
                   "획득 전 초과분이 0과 구별되지 않는 것은 0이라는 증거가 아니다(시드별 부호를 함께 본다). "
                   "재료: 첫 회전초밥(2-4) 전 재료는 PvE 무작위 드롭이라 정책이 고른 것이 아니다(2-1 증강 일부가 아이템을 줄 수 있음). "
                   "이 구간에서도 재료 쪽 캐리를 고르면 '재료→캐리' 방향의 근거가 된다.\n")
    A.section("추가 1. 결정 시점 기준 조건부 분석 (fig_decision_time_conditioning.png, tab_decision_time.md)",
              tab + "\n" + "\n".join(body))
    return verdicts


CONT_CPS = [("32", "3-2"), ("41", "4-1"), ("51", "5-1")]


def contention_path(A: Analyzer, run: str, is_bot: bool, lobby: str = "default") -> Path:
    """경합 기록 파일: 기본 로비 <run>__contention.csv, 그 밖의 로비 <run>__<lobby>__contention.csv (봇은 bot_ 접두어)."""
    stem = f"bot_{run}" if is_bot else run
    return A.eval_dir / (f"{stem}__contention.csv" if lobby == "default" else f"{stem}__{lobby}__contention.csv")


def contention_frame(A: Analyzer, e: Ent, lobby: str = "default") -> pd.DataFrame:
    """run별 경합 기록 → 긴 표(run, game, cp, chosen, others, less, ap_more, kind, kc0..kc2). 출처: contention_path
    (scripts/eval_contention.py, 같은 판 집합) 또는 평가 CSV 자체의 others_line_* 열(3차 파일럿 래퍼 형식).
    kind = 고른 라인 종류(0 리롤, 1 4코, 2 고밸류), kc<k> = 종류 k의 다른 생존자 수(AD+AP)."""
    frames = []
    for run in e.runs:
        p = contention_path(A, run, e.is_bot, lobby)
        g = A.read(p)
        base = e.games[e.games.run == run] if len(e.games) else pd.DataFrame(columns=["game", "placement"])
        if g is not None and len(base):
            chk = g.merge(base[["game", "placement"]], on="game", suffixes=("", "_eval"))
            bad = int((chk.placement != chk.placement_eval).sum())
            if bad:
                A.log(f"{p.name}: 평가 CSV와 등수가 다른 판 {bad}개 (판 집합·정책 확인 필요)")
        elif g is None and any(f"others_line_{cp}" in base.columns for cp, _ in CONT_CPS):
            g = base
        elif g is None:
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
            # 고른 종류 안에서 AP 쪽이 더 붐볐나 (동률 NaN) — '덜 붐비는 유형'이 AP 고정 선호로만 설명되는지 확인용
            ap_more = [np.nan if c[i | 1] == c[i & ~1] else float(c[i | 1] > c[i & ~1]) for c, i in zip(cnt, ch)]
            frames.append(pd.DataFrame({"run": run, "game": x.game.to_numpy(), "cp": label,
                                        "chosen": [c[i] for c, i in zip(cnt, ch)], "is_ap": [float(i % 2) for i in ch],
                                        "others": [(sum(c) - c[i]) / 5 for c, i in zip(cnt, ch)], "less": less,
                                        "ap_more": ap_more, "kind": [i // 2 for i in ch],
                                        **{f"kc{k}": [c[2 * k] + c[2 * k + 1] for c in cnt] for k in range(3)}}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fig_contention(A: Analyzer, agents: list[Ent], bots: list[Ent]) -> None:
    data = [(e, contention_frame(A, e)) for e in agents + bots]
    data = [(e, f) for e, f in data if len(f)]
    if not data:
        return A.skip("fig_contention", "경합 기록 없음 (<run>__contention.csv 없음 — scripts/eval_contention.py로 생성)")
    cps = [label for _, label in CONT_CPS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    w = 0.8 / len(data)
    rows, body, cont_split = [], [], []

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
        if not e.is_bot:
            for xi, c in zip(x, cps):
                seed_dots(axes[0], xi, per_run(f, "chosen", f.cp == c), w)
                seed_dots(axes[1], xi, per_run(f.dropna(subset=["less"]), "less", f.dropna(subset=["less"]).cp == c),
                          w, pct=True)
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
                        + ("(95% CI가 50%를 포함해 50%와 구별되지 않는다, 검정력 제한)." if abs(r["mean"] - 0.5) <= r["half"]
                           else "(95% CI가 50%를 포함하지 않는다)."))
            f51 = f[(f.cp == "5-1")].dropna(subset=["less", "ap_more"])
            parts = []
            for side, name in [(1.0, "AP 쪽이 더 붐빌 때(AD를 골라야 덜 붐빔)"), (0.0, "AD 쪽이 더 붐빌 때(AP를 골라야 덜 붐빔)")]:
                sub = f51[f51.ap_more == side]
                cnt = sub.groupby("run").size()
                sub = sub[sub.run.isin(cnt[cnt >= 20].index)]
                rr = ci_scalar(sub, "less", e.unit) if len(sub) else None
                parts.append(f"{name} {fmt(rr, True)}")
                cont_split.append([e.label, name, fmt(rr, True)])
            body.append(f"  - 붐비는 쪽별로 나누면: " + "; ".join(parts) + ". 두 경우 모두 50%보다 높아야 "
                        "'한쪽 캐리 유형 고정 선호'가 아니라 경합을 보고 고른 것으로 읽는다.")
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
    fig.suptitle("결정 시점 라인 경합 (scripts/eval_contention.py 기록; 에이전트: 시드 평균 ± 95% CI, 점 = 시드별 값; 봇: 판 단위 CI)")
    fig.tight_layout()
    A.save(fig, "fig_contention.png")
    tab = md_table(["정책", "시점", "판 수", "고른 라인 경합", "다른 5개 라인 평균", "덜 붐비는 유형 선택"], rows)
    A.save_md("# 결정 시점 라인 경합\n\n경합 = 에이전트를 뺀 생존자 중 같은 라인(종류×AD/AP)인 인원. "
              "기본 로비는 봇 구성이 고정이라 경합 변화 폭이 작다.\n\n" + tab
              + "\n## 5-1 덜 붐비는 캐리 유형 선택, 붐비는 쪽별 (그 조건 판 20개 이상인 run만)\n\n"
              + md_table(["정책", "조건", "덜 붐비는 유형 선택"], cont_split), "tab_contention.md")
    body.append("- **'고른 라인 경합 vs 다른 5개 라인 평균'은 적응의 근거가 아니다.** 적응하지 않는 고정 라인 봇(리롤봇·4코봇)도 "
                "같은 모양(고른 라인이 더 낮음)이 나온다. 고밸류 종류에 봇 3명이 몰려 있어 그 종류를 피하기만 해도 이 값이 생긴다. "
                "캐리 유형(AD/AP) 경합 반응은 재료로 층화한 값(tab_contention_material.md)으로 판단한다.")
    A.section("결정 시점 라인 경합 (fig_contention.png, tab_contention.md)", tab + "\n" + "\n".join(body))


# ------------------------------------------------------------------ 추가 6. 랜덤 로비 라인 종류 경합
KIND_BINS = ["0–1", "2", "3", "4+"]
KIND_CPS = ["3-2", "5-1"]


def kind_long(f: pd.DataFrame) -> pd.DataFrame:
    """결정 1개 → 라인 종류 3행: (run, game, cp, k, n = 종류 k의 다른 생존자 수, picked = 그 종류를 골랐나)."""
    parts = [f.assign(k=k, n=f[f"kc{k}"], picked=(f.kind == k).astype(float)) for k in range(3)]
    out = pd.concat(parts, ignore_index=True)[["run", "game", "cp", "k", "n", "picked"]]
    out["bin"] = pd.cut(out.n, [-1, 1, 2, 3, 99], labels=KIND_BINS)
    return out


def within_kind_slope(d: pd.DataFrame) -> float:
    """라인 종류 고정효과를 둔 선형 기울기 = 같은 종류의 다른 생존자가 1명 늘 때 그 종류를 고를 확률의 변화.
    종류마다 평균을 빼므로 '원래 많이 고르는 종류'의 차이는 기울기에 들어가지 않는다."""
    x = d.n - d.groupby("k").n.transform("mean")
    y = d.picked - d.groupby("k").picked.transform("mean")
    den = float((x * x).sum())
    return float((x * y).sum()) / den if den > 0 else np.nan


def slope_boot_ci(d: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """한 run·한 시점의 within_kind_slope에 대한 판 단위 부트스트랩 95% 구간(판을 복원 추출, 판 안의 종류 3행은 함께).
    종류별 합으로 기울기를 쓰면 가중치 행렬 곱 한 번으로 계산된다:
    기울기 = Σ_k (Sxy_k − Sx_k·Sy_k/N) / Σ_k (Sxx_k − Sx_k²/N)."""
    n = d.pivot_table(index="game", columns="k", values="n").dropna()
    y = d.pivot_table(index="game", columns="k", values="picked").reindex(n.index)
    N, Y = n.to_numpy(float), y.to_numpy(float)
    G = len(N)
    if G < 20:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    W = rng.multinomial(G, np.full(G, 1 / G), size=n_boot).astype(float)  # (B, G) 판별 뽑힌 횟수
    Sx, Sy, Sxy, Sxx = W @ N, W @ Y, W @ (N * Y), W @ (N * N)
    num = (Sxy - Sx * Sy / G).sum(axis=1)
    den = (Sxx - Sx * Sx / G).sum(axis=1)
    b = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    return float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))


def fig_kind_contention(A: Analyzer) -> None:
    lob = "random"
    ents = []
    for key, label, color, runs in [("dqn", "DQN (기본 로비 학습)", ALGO_COLOR["dqn"], list(A.select("dqn").run)),
                                    ("ppo", "PPO (기본 로비 학습)", ALGO_COLOR["ppo"], list(A.select("ppo").run)),
                                    ("dqn_rand", "DQN (랜덤 로비 학습)", "#0b4fa3",
                                     list(A.select("dqn", lobby="random").run))]:
        e = A.ent(key, label, color, runs, lobby=lob) if runs else None
        if e is not None:
            ents.append(e)
    empty = pd.DataFrame(columns=["run", "game", "placement"])
    ents += [Ent(f"bot_{b}", BOT_KO[b], BOT_COLOR[b], [b], empty, is_bot=True) for b in BOTS if b != "random"]
    data = [(e, contention_frame(A, e, lob)) for e in ents]
    data = [(e, kind_long(f)) for e, f in data if len(f)]
    if not any(not e.is_bot for e, _ in data):
        return A.skip("fig_kind_contention", "랜덤 로비 경합 기록 없음 (<run>__random__contention.csv)")
    fig, axes = plt.subplots(len(KIND_CPS), 4, figsize=(18, 4.4 * len(KIND_CPS)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    rows, seed_rows, body = [], [], []
    ag = [(e, d) for e, d in data if not e.is_bot]
    for r, cp in enumerate(KIND_CPS):
        for kk, kind in enumerate(LINES):
            ax = axes[r, kk]
            for j, (e, d) in enumerate(data):
                sub = d[(d.cp == cp) & (d.k == kk)]
                t = ci_table(sub, "bin", "picked", e.unit).reindex(KIND_BINS)
                t = t.where(t.n_games >= 20)
                off = (j - (len(data) - 1) / 2) * 0.06
                x = np.arange(len(KIND_BINS)) + off
                if e.is_bot:  # 봇은 라인이 고정(항상 0% 또는 100%)이라 기울기 패널에만 그린다
                    continue
                ax.errorbar(x, 100 * t["mean"], yerr=pct_yerr(100 * t["mean"], 100 * t["half"], True), color=e.color,
                            marker="o", capsize=3, lw=2, elinewidth=1,
                            ecolor=matplotlib.colors.to_rgba(e.color, 0.45), label=e.label)
                for run, g in sub.groupby("run"):  # 시드별 (판 20개 이상 칸)
                    s = g.groupby("bin", observed=False).picked.agg(["mean", "size"]).reindex(KIND_BINS)
                    s = s[s["size"] >= 20]
                    ax.plot([KIND_BINS.index(b) + off for b in s.index], 100 * s["mean"], color=e.color, lw=0.7,
                            alpha=0.35)
            ax.set_xticks(range(len(KIND_BINS)), KIND_BINS)
            ax.set_ylim(-3, 103)
            ax.set_xlabel(f"{cp} 결정 시점, {LINE_KO[kind]} 종류의 다른 생존자 수 (명)")
            ax.set_ylabel(f"{LINE_KO[kind]} 종류를 고른 비율 (%)")
            ax.set_title(f"{cp}: {LINE_KO[kind]} 종류 경합 vs 선택")
        # 시드별 종류 고정효과 기울기
        ax = axes[r, 3]
        for j, (e, d) in enumerate(data):
            sub = d[d.cp == cp]
            per = [{"run": run, "game": 0, "slope": within_kind_slope(g)} for run, g in sub.groupby("run")]
            per = pd.DataFrame(per).dropna()
            if per.empty:
                continue
            if e.is_bot:  # 봇은 run 1개 → 판 단위 부트스트랩 대신 점추정만
                ax.scatter([j], [100 * per.slope.iloc[0]], color=e.color, marker="s", s=25, zorder=3)
                rows.append([e.label, cp, 1, f"{100 * per.slope.iloc[0]:+.1f}%p (봇, 고정 라인)", "—"])
                continue
            m = ci_scalar(per, "slope", "seed")
            ax.errorbar([j], [100 * m["mean"]], yerr=[[100 * m["half"]], [100 * m["half"]]], color=e.color, marker="o",
                        capsize=4, markersize=7, lw=0, elinewidth=2)
            seed_dots(ax, j, per.slope.tolist(), 0.8, pct=True)
            n_neg = int((per.slope < 0).sum())
            rows.append([e.label, cp, len(per), f"{100 * m['mean']:+.1f} ± {100 * m['half']:.1f}%p", f"{n_neg}/{len(per)}"])
            for p_ in per.itertuples():
                kinds = []
                g = sub[sub.run == p_.run]
                lo_b, hi_b = slope_boot_ci(g)
                for kk, kind in enumerate(LINES):
                    gk = g[g.k == kk]
                    lo, hi = gk[gk.n <= 1].picked, gk[gk.n >= 4].picked
                    kinds.append(f"{100 * lo.mean():.0f}% → {100 * hi.mean():.0f}%" if len(lo) >= 20 and len(hi) >= 20
                                 else f"{100 * gk.picked.mean():.0f}% (칸 부족)")
                sig = "" if np.isnan(lo_b) else " *" if hi_b < 0 or lo_b > 0 else ""
                seed_rows.append([e.label, cp, p_.run, f"{100 * p_.slope:+.1f}%p [{100 * lo_b:+.1f}, {100 * hi_b:+.1f}]{sig}"]
                                 + kinds)
            lo_, hi_ = m["mean"] - m["half"], m["mean"] + m["half"]
            verdict = "0보다 작다(경합이 많을수록 덜 고른다)" if hi_ < 0 else "0보다 크다" if lo_ > 0 else "0과 구별되지 않는다"
            body.append(f"- {e.label}, {cp}: 같은 종류의 다른 생존자가 1명 늘 때 그 종류 선택 확률 "
                        f"{100 * m['mean']:+.1f} ± {100 * m['half']:.1f}%p (시드 {len(per)}개, 음수 {n_neg}개) — CI가 {verdict}.")
        ax.axhline(0, color="#8c8c8c", ls="--", lw=1)
        ax.set_xticks(range(len(data)), [e.label for e, _ in data], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("기울기 (%p / 경합 1명)")
        ax.set_title(f"{cp}: 종류 고정효과 기울기 (점 = 시드별)")
    handles = [plt.Line2D([], [], color=e.color, marker="o" if not e.is_bot else "s", ls="-" if not e.is_bot else ":",
                          label=e.label) for e, _ in data]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("랜덤 로비 1000판: 같은 라인 종류의 다른 생존자 수에 따른 종류 선택 (에이전트: 굵은 선 = 시드 평균 ± 95% CI, "
                 "얇은 선 = 시드별; 판 20개 이상 칸만; 고정 라인 봇은 오른쪽 기울기 패널에만)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    A.save(fig, "fig_kind_contention.png")
    tab = md_table(["정책", "시점", "시드", "기울기 (%p / 경합 1명, 시드 평균 ± 95% CI)", "음수인 시드"], rows)
    stab = md_table(["정책", "시점", "run", "기울기 [판 단위 부트스트랩 95%], * = 0 제외", "리롤: 경합 0–1명 → 4명+", "4코: 0–1명 → 4명+",
                     "고밸류: 0–1명 → 4명+"], seed_rows)
    A.save_md("# 랜덤 로비 라인 종류 경합 (scripts/eval_contention.py --lobby random, 1000판, seed 12345)\n\n"
              "기울기 = 라인 종류 고정효과를 둔 선형 회귀(그 종류를 골랐나 ~ 그 종류의 다른 생존자 수)의 기울기. "
              "음수면 같은 종류를 노리는 사람이 많을수록 그 종류를 덜 고른다. 3-2는 거의 모두 살아 있어 경합 수가 "
              "로비 구성(무작위)으로 정해지고, 5-1은 생존 여부가 섞인다.\n\n" + tab
              + "\n## 시드별 기울기와 종류별 선택률 (경합 0–1명 → 4명 이상, 각 칸 판 20개 이상일 때)\n\n" + stab,
              "tab_kind_contention.md")
    A.section("추가 6. 랜덤 로비 라인 종류 경합 (fig_kind_contention.png, tab_kind_contention.md)",
              tab + "\n" + "\n".join(body))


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
            cond.append("있음" if "증강→라인" in v or "증강을 보고" in v or "양방향" in v else "판정 보류" if "보류" in v else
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


# ------------------------------------------------------------------ 추가 3. PPO 단일 전략 붕괴: 엔트로피·학습률
def ppo_settings(A: Analyzer) -> list[tuple[str, str, list[str]]]:
    """(라벨, 색, run 목록): PPO 기본·엔트로피·학습률 변형 + DQN 기본(참고)."""
    out = []
    ent = A.select("ppo", vary="ent_coef")
    for v in sorted(set(ent.ent_coef)):
        out.append((f"PPO ent {v:g}" + (" (기본)" if np.isclose(v, HP_DEFAULT["ppo"]["ent_coef"]) else ""),
                    ALGO_COLOR["ppo"], list(ent[np.isclose(ent.ent_coef, v)].run)))
    lr = A.select("ppo", vary="lr")
    for v in sorted(set(lr.lr)):
        if not np.isclose(v, HP_DEFAULT["ppo"]["lr"]):
            out.append((f"PPO lr {v:g}", "#f9a66c", list(lr[np.isclose(lr.lr, v)].run)))
    mf = list(A.select("ppo_mf").run)
    if mf:
        out.append(("PPO-MF (출력 분리)", ALGO_COLOR["ppo_mf"], mf))
    dqn = list(A.select("dqn").run)
    if dqn:
        out.append(("DQN 기본 (참고)", ALGO_COLOR["dqn"], dqn))
    return [o for o in out if o[2]]


def fig_ppo_entropy(A: Analyzer) -> None:
    per = []
    for label, color, runs in ppo_settings(A):
        for run in runs:
            g = A.read(A.eval_path(run))
            d = A.read(A.eval_path(run).with_name(f"{run}_decisions.csv"))
            if g is None:
                continue
            g = add_game_cols(g)
            if d is not None:
                r_ = d[d.phase == "ROUND"]
                pvp_games = set(r_[(r_.chosen_loss_mode == 1) & is_pvp(r_)].game)
                g["used_loss"] = g.game.isin(pvp_games).astype(float)  # PvP 기준 (PvE 연패 선택 제외)
            vc = g.line6.value_counts(normalize=True)
            per.append({"setting": label, "color": color, "run": run, "game": 0, "top_line": vc.iloc[0],
                        "top_name": vc.index[0], "n_lines5": int((vc >= 0.05).sum()),
                        "n_actions": d[d.phase == "ROUND"].action.nunique() if d is not None else np.nan,
                        "used_loss": g.used_loss.mean(), "placement": g.placement.mean()})
    df = pd.DataFrame(per)
    n_ppo = 0 if df.empty else df[df.setting.str.startswith("PPO")].setting.nunique()
    if n_ppo < 2:
        return A.skip("fig_ppo_entropy", f"평가된 PPO 설정 {n_ppo}개 (2개 이상 필요)")
    order = list(dict.fromkeys(df.setting))
    colors = df.drop_duplicates("setting").set_index("setting").color
    panels = [("top_line", "최다 라인 비율 (%, 6종)", True), ("n_actions", "사용한 라운드 행동 수 (96개 중)", False),
              ("placement", "평균 등수 (낮을수록 좋음)", False)]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    res = {}
    for ax, (v, name, pct) in zip(axes, panels):
        t = ci_table(df, "setting", v, "seed").reindex(order)
        res[v] = t
        for i, s in enumerate(order):
            bar_ci(ax, [i], [t.loc[s]], colors[s], 0.65, pct=pct)
            seed_dots(ax, i, df[df.setting == s][v].tolist(), 0.65, pct=pct,
                      label="시드별 값" if i == 0 and v == "top_line" else None)
        ax.set_xticks(range(len(order)), order, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(name)
        ax.set_title(name.split(" (")[0])
    axes[0].set_ylim(0, 105)
    axes[0].legend(fontsize=7, loc="lower left")
    axes[2].set_ylim(1, None)
    axes[2].axhline(4.5, color="#8c8c8c", ls="--", lw=1)
    fig.suptitle("PPO 설정별 단일 전략 붕괴: 엔트로피 계수·학습률 (run별 1000판 값의 시드 평균 ± 95% CI, 점 = 시드별 값)")
    fig.tight_layout()
    A.save(fig, "fig_ppo_entropy.png")
    rows = [[s, int(res["placement"].loc[s, "n_units"]), fmt(res["top_line"].loc[s], True), fmt(res["n_actions"].loc[s]),
             fmt(res["placement"].loc[s])] for s in order]
    tab = md_table(["설정", "시드", "최다 라인 비율 (6종)", "라운드 행동 수", "평균 등수"], rows)
    A.save_md("# PPO 설정별 라인 다양성 (참고: DQN 기본)\n\n" + tab, "tab_ppo_entropy.md")
    run_rows = [[r.setting, r.run, r.top_name, f"{100 * r.top_line:.1f}%", r.n_lines5, r.n_actions,
                 f"{100 * r.used_loss:.0f}%", f"{r.placement:.3f}"] for r in df.itertuples()]
    A.save_md("# run별 라인 고정 여부\n\n최다 라인 = 1000판 중 가장 많이 끝난 라인(종류-캐리 유형). "
              "5% 이상 라인 수 = 판의 5% 이상에서 최종 라인이었던 라인 수.\n\n"
              + md_table(["설정", "run", "최다 라인", "비율", "5% 이상 라인 수", "라운드 행동 수", "PvP 연패 사용 판",
                          "평균 등수"], run_rows), "tab_ppo_runs.md")
    ppo = df[df.setting.str.startswith("PPO ")]  # 단일 softmax PPO (PPO-MF는 따로 적는다)
    n_fixed = int((ppo.top_line >= 0.95).sum())
    body = [tab, f"- PPO run {len(ppo)}개 중 {n_fixed}개가 1000판의 95% 이상을 한 라인(6종)으로 끝냈다. 고정된 라인은 시드마다 "
                 "다르다(" + ", ".join(f"{k} {v}개" for k, v in ppo.top_name.value_counts().items()) + "; tab_ppo_runs.md).",
            "- 기본 설정 대비 비교: " + "; ".join(
                f"{s} — 최다 라인 " + compare(res["top_line"].loc[s], res["top_line"].loc[order[0]], s, order[0], pct=True)
                for s in order[1:] if s.startswith("PPO")),
            "- 3차 파일럿 PPO(계수 0.01)는 단일 라인 100%, 라운드 행동 4개였다(pilot3.md §3)."]
    mf = df[df.setting.str.startswith("PPO-MF")]
    if len(mf):
        body.append(f"- 확장 B1 PPO-MF(행동 출력을 레벨업·리롤·라인·연패 헤드로 분리, 나머지는 기본 PPO와 같음): run {len(mf)}개 중 "
                    f"{int((mf.top_line >= 0.95).sum())}개가 95% 이상 한 라인 ("
                    + ", ".join(f"{k} {v}개" for k, v in mf.top_name.value_counts().items()) + "; tab_ppo_mf.md).")
    A.section("추가 3. PPO 엔트로피·학습률과 단일 전략 붕괴 (fig_ppo_entropy.png, tab_ppo_entropy.md, tab_ppo_runs.md)",
              "\n".join(body))


# ------------------------------------------------------------------ 추가 4. 증강 선택 (제시됐을 때 고른 비율)
AUG_ROUNDS = [("21", 2, 1), ("32", 3, 2), ("42", 4, 2)]
AUG_NAMES = [a.name for a in AUGMENTS]


def augment_frame(A: Analyzer, e: Ent) -> pd.DataFrame:
    """제시 1건당 1행(run, game, stage, round, aug, picked, cur_kind). 출처: <eval>/<run>__augments.csv
    (scripts/eval_augments.py). cur_kind = 그 증강 결정 시점의 현재 라인 종류(결정 로그 AUGMENT 행의 line // 2)."""
    frames = []
    for run in e.runs:
        p = A.eval_dir / (f"bot_{run}__augments.csv" if e.is_bot else f"{run}__augments.csv")
        g = A.read(p)
        if g is None:
            continue
        dp = A.eval_dir / (f"bot_{run}_decisions.csv" if e.is_bot else f"{run}_decisions.csv")
        dec = A.read(dp)
        cur = None
        if dec is not None:
            cur = dec[dec.phase == "AUGMENT"][["game", "stage", "round", "line"]].copy()
            cur["cur_kind"] = cur.line.map(lambda x: LINES[int(x) // 2] if not pd.isna(x) else np.nan)
        for k, s, r in AUG_ROUNDS:
            x = g[g[f"chosen_{k}"].notna() & (g[f"chosen_{k}"].astype(str) != "")]
            f = pd.DataFrame({"run": run, "game": x.game.to_numpy(), "stage": s, "round": r,
                              "aug": x[f"offers_{k}"].str.split(";").to_numpy(), "chosen": x[f"chosen_{k}"].to_numpy()})
            f = f.explode("aug")
            f["picked"] = (f.aug == f.chosen).astype(float)
            if cur is not None:
                f = f.merge(cur[["game", "stage", "round", "cur_kind"]], on=["game", "stage", "round"], how="left")
            else:
                f["cur_kind"] = np.nan
            frames.append(f.drop(columns="chosen"))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fig_augment_choice(A: Analyzer, agents: list[Ent], bots: list[Ent]) -> None:
    data = [(e, augment_frame(A, e)) for e in agents + [b for b in bots if b.key != "bot_random"]]
    data = [(e, f) for e, f in data if len(f)]
    ag = [(e, f) for e, f in data if not e.is_bot]
    if not ag:
        return A.skip("fig_augment_choice", "증강 제시 기록 없음 (<run>__augments.csv — scripts/eval_augments.py로 생성)")
    fig, axes = plt.subplots(2, 1, figsize=(15, 10), gridspec_kw={"height_ratios": [1, 1.25]})
    w = 0.8 / len(ag)
    res, body = {}, []
    for k, (e, f) in enumerate(ag):
        t = ci_table(f, "aug", "picked", e.unit).reindex(AUG_NAMES)
        res[e.key] = t
        x = np.arange(len(AUG_NAMES)) + (k - (len(ag) - 1) / 2) * w
        bar_ci(axes[0], x, [t.loc[a] if not pd.isna(t.loc[a, "mean"]) else None for a in AUG_NAMES], e.color, w,
               e.label, pct=True)
        for i, a in enumerate(AUG_NAMES):
            seed_dots(axes[0], x[i], per_run(f, "picked", f.aug == a), w, pct=True,
                      label="시드별 값" if (i, k) == (0, 0) else None)
    axes[0].axhline(100 / 3, color="#8c8c8c", ls="--", lw=1, label="무작위 선택 (33%)")
    axes[0].set_xticks(range(len(AUG_NAMES)), AUG_NAMES, rotation=30, ha="right")
    axes[0].set_ylabel("제시됐을 때 고른 비율 (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("증강별 선택률 (제시 3개 중 고른 비율, 시드 평균 ± 95% CI, 점 = 시드별 값)", pad=24)
    axes[0].legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    # 시드별 히트맵 (+ 봇 참고)
    rows, labels = [], []
    for e, f in data:
        m = f.groupby(["run", "aug"]).picked.mean().unstack().reindex(columns=AUG_NAMES)
        for run in e.runs:
            if run in m.index:
                rows.append(m.loc[run].to_numpy(dtype=float))
                labels.append(e.label if e.is_bot else f"{e.label} {run.split('_')[2]}")
    mat = np.array(rows) * 100
    im = axes[1].imshow(mat, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(mat):
        if not np.isnan(v):
            axes[1].text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                         color="white" if v > 60 else "#222222")
    axes[1].set_xticks(range(len(AUG_NAMES)), AUG_NAMES, rotation=30, ha="right")
    axes[1].set_yticks(range(len(labels)), labels, fontsize=8)
    axes[1].grid(False)
    axes[1].set_title("run별 선택률 (%) — 행 = 시드(에이전트) 또는 봇(참고)")
    fig.colorbar(im, ax=axes[1], fraction=0.02, pad=0.01, label="선택률 (%)")
    fig.suptitle("증강 선택: 제시됐을 때 고른 비율 (기본 로비 1000판, scripts/eval_augments.py 기록)")
    fig.tight_layout()
    A.save(fig, "fig_augment_choice.png")
    # 표: 알고리즘(시드 CI) + 봇(판 단위)
    hdr = ["증강"] + [e.label for e, _ in data]
    tabs = {e.key: ci_table(f, "aug", "picked", e.unit).reindex(AUG_NAMES) for e, f in data}
    rows_md = [[a] + [fmt(tabs[e.key].loc[a], True) if not pd.isna(tabs[e.key].loc[a, "mean"]) else "—"
                      for e, _ in data] for a in AUG_NAMES]
    tab = md_table(hdr, rows_md)
    seed_tab = md_table(["run"] + AUG_NAMES, [[l] + [f"{v:.0f}" if not np.isnan(v) else "—" for v in r]
                                              for l, r in zip(labels, mat)])
    A.save_md("# 증강 선택률 (제시됐을 때 고른 비율)\n\n에이전트: 시드 평균 ± 95% CI, 봇: 판 단위 CI. "
              "무작위로 고르면 33%.\n\n" + tab + "\n## run별 선택률 (%)\n\n" + seed_tab, "tab_augment_choice.md")
    # 현재 라인 종류별 리롤 증강 선택률 (라인 → 증강 방향 확인)
    cond_rows = []
    for e, f in ag:
        for a in ["리롤 도우미", "리롤 뭉치"]:
            fa = f[f.aug == a].dropna(subset=["cur_kind"]).assign(is_rr=lambda x: x.cur_kind == "reroll")
            cells = []
            for flag in [True, False]:
                sub = fa[fa.is_rr == flag]
                cnt = sub.groupby("run").size()
                keep = cnt[cnt >= 20].index
                r = ci_scalar(sub[sub.run.isin(keep)], "picked", e.unit) if len(keep) else None
                cells.append((r, int(cnt.sum()), len(keep)))
            # 시드 안에서 짝지은 차이 (리롤 라인일 때 − 아닐 때), 두 조건 모두 제시 20회 이상인 시드만
            pr = fa.groupby(["run", "is_rr"]).picked.agg(["mean", "size"]).unstack()
            ok = pr[(pr["size"] >= 20).all(axis=1)] if len(pr.columns) == 4 else pr.iloc[0:0]
            pdiff = pd.DataFrame({"run": ok.index, "game": 0,
                                  "d": (ok["mean"][True] - ok["mean"][False]).to_numpy() if len(ok) else []})
            dcell = (fmt(ci_scalar(pdiff, "d", "seed" if len(pdiff) >= 2 else "game"), True)
                     + f" (시드 {len(pdiff)}개 중 {int((pdiff.d > 0).sum())}개 양수)") if len(pdiff) else "—"
            cond_rows.append([e.label, a] + [f"{fmt(r, True)} ({n}회, 시드 {ns})" if r is not None else f"— ({n}회)"
                                             for r, n, ns in cells] + [dcell])
            seeds = f[f.aug == a].groupby("run").picked.agg(["mean", "size"])
            zero = [f"{run.split('_')[2]}" for run, s in seeds.iterrows() if s["mean"] == 0 and s["size"] >= 20]
            body.append(f"- {e.label}, {a}: 제시됐을 때 선택률 {fmt(res[e.key].loc[a], True)}; 시드별 "
                        + ", ".join(f"{run.split('_')[2]} {100 * s['mean']:.0f}% ({int(s['size'])}회)"
                                    for run, s in seeds.iterrows())
                        + (f". 제시 20회 이상인데 한 번도 고르지 않은 시드: {', '.join(zero)}." if zero else "."))
    ctab = md_table(["정책", "증강", "현재 라인 = 리롤일 때 선택률", "현재 라인 ≠ 리롤일 때 선택률",
                     "시드별 차이 (= − ≠)"], cond_rows)
    A.save_md("# 현재 라인 종류별 리롤 증강 선택률\n\n현재 라인 = 증강 결정 시점의 라인(직전 라운드 결정). "
              "시드 CI에는 그 조건에서 제시 20회 이상인 시드만 넣는다.\n\n" + ctab, "tab_augment_by_line.md")
    for e, _ in ag:
        t = res[e.key].dropna(subset=["mean"]).sort_values("mean", ascending=False)
        body.append(f"- {e.label} 선택률 상위 3: " + ", ".join(f"{a} {fmt(t.loc[a], True)}" for a in t.index[:3])
                    + "; 하위 3: " + ", ".join(f"{a} {fmt(t.loc[a], True)}" for a in t.index[-3:]) + ".")
    A.section("추가 4. 증강 선택 (fig_augment_choice.png, tab_augment_choice.md, tab_augment_by_line.md)",
              tab + "\n" + ctab + "\n" + "\n".join(body))


# ------------------------------------------------------------------ 추가 5. 모든 조건의 경합 요약
def tab_contention_all(A: Analyzer) -> None:
    rows = []
    keys = A.runs.assign(tag=A.runs.run.str.replace(r"^.*?_s\d+_", "", regex=True)).groupby(["group", "algo", "tag"],
                                                                                          sort=False)
    for (grp, algo, tag), r in keys:
        e = A.ent(f"{grp}_{algo}_{tag}", f"{grp} {ALGO_KO[algo]} {tag}", None, list(r.run))
        if e is None:
            continue
        f = contention_frame(A, e)
        if f.empty:
            continue
        f = f[f.cp == "5-1"]
        d = f.assign(diff=f.chosen - f.others)
        rows.append([e.label, len(e.runs), fmt(ci_scalar(f, "chosen", e.unit)), fmt(ci_scalar(f, "others", e.unit)),
                     fmt(ci_scalar(d, "diff", e.unit)), fmt(ci_scalar(f.dropna(subset=["less"]), "less", e.unit), True)])
    for b in BOTS:
        e = A.ent(f"bot_{b}", BOT_KO[b], None, [b], is_bot=True)
        f = contention_frame(A, e) if e else pd.DataFrame()
        if len(f):
            f = f[f.cp == "5-1"]
            d = f.assign(diff=f.chosen - f.others)
            rows.append([e.label + " (봇)", 1, fmt(ci_scalar(f, "chosen", "game")), fmt(ci_scalar(f, "others", "game")),
                         fmt(ci_scalar(d, "diff", "game")),
                         fmt(ci_scalar(f.dropna(subset=["less"]), "less", "game"), True)])
    if not rows:
        return A.skip("tab_contention_all", "경합 기록 없음")
    tab = md_table(["조건", "시드", "5-1 고른 라인 경합", "다른 5개 라인 평균", "차이 (고른 − 다른)",
                    "덜 붐비는 캐리 유형 선택"], rows)
    A.save_md("# 모든 조건의 5-1 라인 경합 (기본 로비 1000판)\n\n시드 ≥2이면 시드 평균 ± 95% CI, 봇은 판 단위 CI. "
              "기본 로비는 봇 구성이 고정이라, 고정 전략(예: 봇이 덜 쓰는 캐리 유형)만으로도 경합이 낮게 나올 수 있다.\n\n" + tab,
              "tab_contention_all.md")
    A.section("추가 5. 모든 조건의 라인 경합 (tab_contention_all.md)", tab)


# ------------------------------------------------------------------ 추가 7. 통계 검정: 짝지은 비교·Welch·다중 비교
STAT_BOTS = ["fasthv", "fourcost", "reroll", "highvalue"]


def run_means(A: Analyzer, runs, val: str = "placement", lobby: str = "default") -> list[float]:
    out = []
    for run in runs:
        g = A.read(A.eval_path(run, lobby))
        if g is not None:
            out.append(float(add_game_cols(g)[val].mean()))
    return out


def paired_vs_bot(A: Analyzer, runs, bot: str) -> list[dict]:
    """run별 같은 판(seed 12345+g)의 (정책 등수 − 봇 등수) 평균과 판 단위 95% CI."""
    b = A.read(A.eval_dir / f"bot_{bot}.csv")
    out = []
    for run in runs:
        g = A.read(A.eval_path(run))
        if g is None or b is None:
            continue
        m = g[["game", "placement"]].merge(b[["game", "placement"]], on="game", suffixes=("", "_b"))
        mm, hh = mean_ci(m.placement - m.placement_b)
        out.append({"run": run, "mean": mm, "half": hh, "n": len(m)})
    return out


def tab_stat_tests(A: Analyzer) -> None:
    tests, paired_rows = [], []

    def add(name, metric, method, r, n, pct=False):
        k = 100 if pct else 1
        tests.append({"name": name, "metric": metric, "method": method, "n": n, "diff": k * r["diff"],
                      "half": k * r["half"], "t": r["t"], "df": r["df"], "p": r["p"], "d": r["d"], "pct": pct})

    dqn, ppo = list(A.select("dqn").run), list(A.select("ppo").run)
    # (1) 정책 vs 봇: 같은 판 짝지은 차이 → 시드별 평균 → 시드 간 일표본 t
    for algo, runs, bots_ in [("dqn", dqn, STAT_BOTS), ("ppo", ppo, ["fasthv"])]:
        for bot in bots_:
            pr = paired_vs_bot(A, runs, bot)
            if len(pr) < 2:
                continue
            r = one_sample_t([x["mean"] for x in pr])
            sd = float(np.std([x["mean"] for x in pr], ddof=1))
            add(f"{ALGO_KO[algo]} − {BOT_KO[bot]}", "평균 등수", "같은 판 짝지은 차이, 시드 간 t",
                {"diff": r["mean"], "half": r["half"], "t": r["t"], "df": r["df"], "p": r["p"],
                 "d": r["mean"] / sd if sd > 0 else np.nan}, f"시드 {len(pr)} × {pr[0]['n']}판")
            n_sig = sum(x["mean"] + x["half"] < 0 for x in pr)
            paired_rows.append([f"{ALGO_KO[algo]} − {BOT_KO[bot]}",
                                ", ".join(f"{x['run'].split('_')[2]} {x['mean']:+.3f} ± {x['half']:.3f}" for x in pr),
                                f"{r['mean']:+.3f} ± {r['half']:.3f}", f"{r['p']:.4f}",
                                f"{n_sig}/{len(pr)}"])
    # (2) DQN vs PPO: 시드 평균끼리 Welch (주), 같은 판 짝지은 차이(판 단위, 참고)
    if len(dqn) >= 2 and len(ppo) >= 2:
        for val, name, pct in [("placement", "평균 등수", False), ("win", "1등 비율", True)]:
            add("DQN − PPO", name, "Welch t (시드 평균)",
                welch_t_vals(run_means(A, dqn, val), run_means(A, ppo, val)), f"시드 {len(dqn)} vs {len(ppo)}", pct)
        gd = [A.read(A.eval_path(r)).set_index("game").placement for r in dqn if A.read(A.eval_path(r)) is not None]
        gp = [A.read(A.eval_path(r)).set_index("game").placement for r in ppo if A.read(A.eval_path(r)) is not None]
        diff = (pd.concat(gd, axis=1).mean(axis=1) - pd.concat(gp, axis=1).mean(axis=1)).dropna()
        mm, hh = mean_ci(diff)
        w = tests[-2]
        paired_rows.append(["DQN − PPO (같은 판, 시드 평균 등수끼리)", f"판 단위 CI {mm:+.3f} ± {hh:.3f} ({len(diff)}판; 시드 "
                            "간 분산을 빼므로 참고용)", f"{w['diff']:+.3f} ± {w['half']:.3f} (Welch, 시드 단위)",
                            f"{w['p']:.4f}", "—"])
    # (3) 하이퍼파라미터: 기본값 대비 Welch
    for algo, f, name in HP_FAMILIES:
        r = A.select(algo, vary=f)
        base = list(r[np.isclose(r[f], HP_DEFAULT[algo][f])].run)
        for v in sorted(set(r[f])):
            if np.isclose(v, HP_DEFAULT[algo][f]):
                continue
            alt = list(r[np.isclose(r[f], v)].run)
            mets = [("placement", "평균 등수", False)] + ([("win", "1등 비율", True)] if (algo, f) == ("dqn", "lr") else [])
            for val, mname, pct in mets:
                a_, b_ = run_means(A, alt, val), run_means(A, base, val)
                if len(a_) >= 2 and len(b_) >= 2:
                    add(f"{name} {v:g} − 기본 {HP_DEFAULT[algo][f]:g}", mname, "Welch t (시드 평균)",
                        welch_t_vals(a_, b_), f"시드 {len(a_)} vs {len(b_)}", pct)
    # (4) 보상
    base = A.ent("ranker", REWARD_KO["ranker"], None, dqn)
    for rw, mets in [("symmetric", [("placement", "평균 등수", False), ("bot2", "7·8등 비율", True),
                                    ("used_loss_pvp", "PvP 연패 사용 판", True)]),
                     ("ranker_centered", [("placement", "평균 등수", False), ("bot2", "7·8등 비율", True)])]:
        e = A.ent(rw, REWARD_KO[rw], None, list(A.select("dqn", reward=rw).run))
        if e is None or base is None or len(e.runs) < 2:
            continue
        ga, gb = loss_cols(A, e), loss_cols(A, base)
        for val, mname, pct in mets:
            add(f"보상 {REWARD_KO[rw]} − {REWARD_KO['ranker']}", mname, "Welch t (시드 평균)",
                welch_t_vals(per_run(ga, val), per_run(gb, val)), f"시드 {len(e.runs)} vs {len(base.runs)}", pct)
    # (5) 로비 일반화: 랜덤 로비 학습 − 기본 로비 학습 (DQN), 평가 로비별
    rnd = list(A.select("dqn", lobby="random").run)
    for lob in ["default"] + LOBBY_VARIANTS:
        a_, b_ = run_means(A, rnd, lobby=lob), run_means(A, dqn, lobby=lob)
        if len(a_) >= 2 and len(b_) >= 2:
            add(f"랜덤 로비 학습 − 기본 로비 학습 (DQN, {LOBBY_KO[lob]} 평가)", "평균 등수", "Welch t (시드 평균)",
                welch_t_vals(a_, b_), f"시드 {len(a_)} vs {len(b_)}")
    if not tests:
        return A.skip("tab_stat_tests", "비교할 조건 없음")
    # (6) 손으로 짠 적응형 봇 기준선: 짝지은 표에만 넣는다(본 실험 뒤 추가한 기준선이라 Holm 가족 밖).
    for bot in BASELINE_BOTS:
        pr = paired_vs_bot(A, dqn, bot)
        if len(pr) >= 2:
            r = one_sample_t([x["mean"] for x in pr])
            paired_rows.append([f"DQN − {BOT_KO[bot]} (Holm 가족 밖)",
                                ", ".join(f"{x['run'].split('_')[2]} {x['mean']:+.3f} ± {x['half']:.3f}" for x in pr),
                                f"{r['mean']:+.3f} ± {r['half']:.3f}", f"{r['p']:.4f}",
                                f"{sum(x['mean'] + x['half'] < 0 for x in pr)}/{len(pr)}"])
    adj = holm([t["p"] for t in tests])
    rows = []
    for t, pa in zip(tests, adj):
        u = "%p" if t["pct"] else "등"
        dp = 1 if t["pct"] else 3
        verdict = ("차이 있음 (Holm 후에도)" if pa < 0.05 else "차이 있음 (보정 전만)" if t["p"] < 0.05
                   else "검출되지 않음 (검정력 제한)")
        rows.append([t["name"], t["metric"], t["method"], t["n"], f"{t['diff']:+.{dp}f} ± {t['half']:.{dp}f}{u}",
                     f"{t['t']:.2f}", f"{t['df']:.1f}", f"{t['p']:.4f}", f"{t['d']:+.2f}", f"{pa:.4f}", verdict])
    tab = md_table(["비교 (A − B)", "지표", "방법 (CI 단위)", "표본", "차이 ± 95% CI", "t", "df", "p", "효과 크기 d",
                    "Holm p", "판정"], rows)
    ptab = md_table(["비교", "시드별 짝지은 차이 (판 단위 95% CI)", "시드 평균 ± 95% CI (시드 단위)", "p",
                     "판 단위 CI가 0 미만인 시드"], paired_rows)
    n_raw = sum(t["p"] < 0.05 for t in tests)
    n_holm = sum(p_ < 0.05 for p_ in adj)
    note = (f"비교 {len(tests)}개(이 표 전체를 한 가족으로 Holm 보정). 보정 전 p < 0.05 {n_raw}개, Holm 보정 후 {n_holm}개. "
            "효과 크기 d: Welch는 두 조건 시드 평균의 표준편차 평균으로, 짝지은 비교는 시드별 차이의 표준편차로 나눈 값(d_z). "
            "시드 3개 조건(df ≈ 2–4)은 검정력이 낮아 '검출되지 않음'이 많다. 행동 분석(증강·재료·경합)은 이 가족에 넣지 않은 "
            "별도의 탐색 분석이다.")
    A.save_md("# 통계 검정: 짝지은 비교·Welch t·다중 비교(Holm)\n\n" + note + "\n\n" + tab
              + "\n## 정책 vs 봇: 같은 판 짝지은 차이 (평균 등수, 음수 = 정책이 좋음)\n\n"
              "모든 정책은 같은 1000판(seed 12345–13344)을 0번 좌석에서 치른다. 시드(run)마다 판별 (정책 − 봇) 등수 차이를 "
              "평균하고(판 단위 CI), 시드별 평균으로 시드 간 t검정을 한다.\n\n" + ptab, "tab_stat_tests.md")
    A.section("추가 7. 통계 검정: 짝지은 비교·Welch·다중 비교 (tab_stat_tests.md)",
              "- " + note + "\n\n" + tab + "\n" + ptab)


def welch_t_vals(a, b) -> dict:
    return welch_from_stats(np.mean(a), np.std(a, ddof=1), len(a), np.mean(b), np.std(b, ddof=1), len(b))


# ------------------------------------------------------------------ 추가 8. 경합 × 재료 층화
MAT_SIGN = ["AD>AP", "AD=AP", "AP>AD"]


def tab_contention_material(A: Analyzer, agents: list[Ent], bots: list[Ent]) -> None:
    """5-1에서 '덜 붐비는 AD/AP'를 고르는 효과 = P(AP | AD 쪽이 붐빔) − P(AP | AP 쪽이 붐빔).
    회전초밥이 공유되고 봇은 재료 많은 쪽 캐리를 고르므로, 붐빔과 에이전트 재료가 상관된다(교란). 결정 시점 재료 부호
    (AD>AP / 같음 / AP>AD)로 층화해 층별 차이를 가중 평균(w = n0·n1/(n0+n1))한다."""
    rows, seed_rows, body = [], [], []
    for e in agents + [b for b in bots if b.key != "bot_random"]:
        f = contention_frame(A, e)
        d = A.decisions(e)
        if f.empty or d.empty:
            continue
        f = f[f.cp == "5-1"].dropna(subset=["ap_more"])
        m = d[(d.stage == 5) & (d["round"] == 1)][["run", "game", "ad", "ap"]].drop_duplicates(["run", "game"])
        x = f.merge(m, on=["run", "game"])
        x["sign"] = np.select([x.ad > x.ap, x.ad < x.ap], ["AD>AP", "AP>AD"], "AD=AP")
        per = []
        for run, g in x.groupby("run"):
            g0, g1 = g[g.ap_more == 0], g[g.ap_more == 1]
            if min(len(g0), len(g1)) < 20:
                continue
            raw = g0.is_ap.mean() - g1.is_ap.mean()
            num = den = 0.0
            strata, dds = [], []
            for sg in MAT_SIGN:
                s0, s1 = g0[g0.sign == sg], g1[g1.sign == sg]
                if min(len(s0), len(s1)) < 5:
                    continue
                w = len(s0) * len(s1) / (len(s0) + len(s1))
                dd = s0.is_ap.mean() - s1.is_ap.mean()
                num, den = num + w * dd, den + w
                dds.append(dd)
                strata.append(f"{sg} {100 * dd:+.0f}%p (n {len(s0)}/{len(s1)})")
            conf = (g1.sign == "AD>AP").mean() - (g0.sign == "AD>AP").mean()
            per.append({"run": run, "raw": raw, "strat": num / den if den else np.nan, "conf": conf,
                        "n_pos_strata": sum(x > 0 for x in dds), "n_strata": len(dds)})
            seed_rows.append([e.label, run, f"{100 * raw:+.1f}%p", f"{100 * num / den:+.1f}%p" if den else "—",
                              "; ".join(strata), f"{100 * conf:+.1f}%p"])
        if not per:
            continue
        p_ = pd.DataFrame(per).assign(game=0)
        unit = "seed" if len(p_) >= 2 else "game"
        rr, rs = ci_scalar(p_, "raw", unit), ci_scalar(p_, "strat", unit)
        pos = int((p_.strat > 0).sum())
        all_pos = int((p_.n_pos_strata == p_.n_strata).sum())
        rows.append([e.label, len(p_), fmt(rr, True), fmt(rs, True), f"{pos}/{len(p_)}", f"{all_pos}/{len(p_)}",
                     fmt(ci_scalar(p_, "conf", unit), True)])
        if not e.is_bot and len(p_) >= 2:
            r = one_sample_t(p_.strat)
            body.append(f"- {e.label}: 층화 전 {fmt(rr, True)} → 재료 부호로 층화 후 {fmt(rs, True)} "
                        f"(시드 단위, t({r['df']}) p = {r['p']:.4f}); 층화 후 양수 {pos}/{len(p_)} 시드, "
                        f"모든 층이 양수인 시드 {all_pos}/{len(p_)}.")
    if not rows:
        return A.skip("tab_contention_material", "경합 기록 또는 결정 로그 없음")
    tab = md_table(["정책", "시드", "층화 전 효과", "재료 부호로 층화한 효과", "층화 후 양수 시드", "모든 층 양수 시드",
                    "교란: AP 붐빌 때 − AD 붐빌 때 재료 AD 우세 비율"], rows)
    stab = md_table(["정책", "run", "층화 전", "층화 후 (가중 평균)", "층별 차이 (n AD 붐빔/AP 붐빔)", "교란 지표"], seed_rows)
    A.save_md("# 5-1 캐리 유형 경합 효과, 재료로 층화 (기본 로비 1000판)\n\n"
              "효과 = P(AP 캐리 | 같은 종류 안에서 AD 쪽이 더 붐빔) − P(AP 캐리 | AP 쪽이 더 붐빔). 양수면 덜 붐비는 쪽을 고른다. "
              "층 = 5-1 결정 시점 보유 재료 부호(완성템 안 재료 포함), 층별 차이를 w = n0·n1/(n0+n1)로 가중 평균(각 칸 5개 이상 층만, "
              "양쪽 20판 이상 run만). 에이전트는 시드 단위 CI, 봇은 run 1개라 점추정. 봇은 재료 많은 쪽 캐리를 고르므로 "
              "층화 후 효과가 0 근처여야 한다(교란 제거 확인용).\n\n" + tab + "\n## run별\n\n" + stab,
              "tab_contention_material.md")
    A.section("추가 8. 경합 × 재료 층화 (tab_contention_material.md)", tab + "\n" + "\n".join(body))


# ------------------------------------------------------------------ 추가 9. PPO 확률적 정책의 라인 엔트로피
def policy_line_stats(model_path: Path, n_games: int, seed0: int = 900000) -> dict:
    """PPO 모델을 확률적으로(샘플링) n_games판 돌려 라운드 결정마다 라인(6종) 주변확률을 잰다.
    H(라인|상태) = 결정별 라인 분포 엔트로피의 평균, H(주변) = 평균 라인 분포의 엔트로피,
    I = H(주변) − H(라인|상태) = 상태와 라인 선택의 상호정보량(0이면 라인 분포가 상태와 무관)."""
    import torch

    from tftrl.actions import Phase
    from tftrl.agents.ppo import PPOAgent, PPOConfig
    from tftrl.agents.ppo_mf import PPOMFAgent
    from tftrl.env import TFTEnv

    ck = torch.load(model_path, map_location="cpu")
    cfg = {**ck["cfg"], "device": "cpu", "hidden": tuple(ck["cfg"]["hidden"])}
    cls = PPOMFAgent if ck.get("algo") == "ppo_mf" else PPOAgent  # PPO-MF: 헤드 곱의 96 결합확률 (FactoredDist.probs)
    agent = cls(ck["obs_dim"], ck["n_actions"], PPOConfig(**cfg))
    agent.load(model_path)
    gen = torch.Generator().manual_seed(0)
    env = TFTEnv(reward="ranker", lobby="default")
    P, places, switches, finals = [], [], [], []
    for g in range(n_games):
        obs, info = env.reset(seed=seed0 + g)
        done, prev, sw = False, None, 0
        while not done:
            is_round = env._decision[0] == Phase.ROUND
            with torch.no_grad():
                dist, _ = agent._dist(torch.as_tensor(obs[None], dtype=torch.float32),
                                      torch.as_tensor(info["action_mask"][None]))
                probs = dist.probs[0]
            a = int(torch.multinomial(probs, 1, generator=gen))
            if is_round:
                P.append(probs.numpy().reshape(2, 4, 6, 2).sum(axis=(0, 1, 3)))
                line = (a % 12) // 2
                sw += prev is not None and line != prev
                prev = line
            obs, _, done, _, info = env.step(a)
        places.append(info["placement"])
        switches.append(sw)
        finals.append(prev)
    P = np.clip(np.array(P), 1e-12, 1)
    h = float(-(P * np.log(P)).sum(1).mean())
    mbar = P.mean(0)
    hm = float(-(mbar * np.log(mbar)).sum())
    return {"h_cond": h, "h_marg": hm, "mi": hm - h, "top_marg": float(mbar.max()),
            "med_max": float(np.median(P.max(1))), "final_top": float(pd.Series(finals).value_counts(normalize=True).iloc[0]),
            "switches": float(np.mean(switches)), "placement": float(np.mean(places)), "n_dec": len(P)}


def tab_ppo_stochastic(A: Analyzer, n_games: int) -> None:
    if n_games <= 0:
        return A.skip("tab_ppo_stochastic", "--policy-games 0")
    per = []
    for label, _, runs in ppo_settings(A):
        if not label.startswith("PPO"):
            continue
        for run in runs:
            mp = A.runs_dir / run / "model.pt"
            if not mp.exists():
                A.log(f"tab_ppo_stochastic: {run}/model.pt 없음 → 건너뜀")
                continue
            t0 = time.time()
            r = policy_line_stats(mp, n_games)
            g = A.read(A.eval_path(run))
            greedy_top = add_game_cols(g).line6.value_counts(normalize=True).iloc[0] if g is not None else np.nan
            per.append({"setting": label, "run": run, "game": 0, "greedy_top": greedy_top, **r})
            A.log(f"tab_ppo_stochastic: {run} {n_games}판 {time.time() - t0:.0f}s")
    if not per:
        return A.skip("tab_ppo_stochastic", "PPO model.pt 없음 (runs/ 는 커밋하지 않음)")
    df = pd.DataFrame(per)
    order = list(dict.fromkeys(df.setting))
    cols = [("h_cond", "H(라인|상태) nats", False), ("h_marg", "H(주변) nats", False), ("mi", "I(상태; 라인) nats", False),
            ("top_marg", "최다 라인 주변확률", True), ("final_top", "샘플링 최다 최종 라인", True),
            ("greedy_top", "greedy 최다 최종 라인", True), ("switches", "판당 라인 전환", False),
            ("placement", "샘플링 평균 등수", False)]
    rows = []
    for s_ in order:
        sub = df[df.setting == s_]
        rows.append([s_, len(sub)] + [fmt(ci_scalar(sub, c, "seed" if len(sub) >= 2 else "game"), pct)
                                      for c, _, pct in cols])
    tab = md_table(["설정", "시드"] + [n for _, n, _ in cols], rows)
    rtab = md_table(["설정", "run"] + [n for _, n, _ in cols],
                    [[r["setting"], r["run"]] + [f"{100 * r[c]:.1f}%" if pct else f"{r[c]:.3f}" for c, _, pct in cols]
                     for r in per])
    A.save_md("# PPO 확률적 정책의 라인 선택 (greedy 평가와 비교)\n\n"
              f"각 run의 model.pt를 샘플링으로 {n_games}판(seed 900000+, 기본 로비) 돌려 라운드 결정마다 라인 6종의 주변확률을 "
              "잰다. 최대 엔트로피 ln 6 = 1.79 nats. H(라인|상태) = 결정별 엔트로피 평균, H(주변) = 평균 분포의 엔트로피, "
              "I = H(주변) − H(라인|상태)는 라인 선택이 상태에 따라 달라지는 정도(0이면 상태와 무관한 잡음). "
              "본문의 PPO 판정(단일 라인 고정)은 greedy(argmax) 평가 기준이다. 설정 행은 시드 단위 95% CI.\n\n"
              + tab + "\n## run별\n\n" + rtab, "tab_ppo_stochastic.md")
    A.section("추가 9. PPO 확률적 정책의 라인 엔트로피 (tab_ppo_stochastic.md)", tab)


# ------------------------------------------------------------------ 추가 10. 확장 B1: 행동 출력 분리 PPO (PPO-MF)
def _log_at(log: pd.DataFrame, col: str, step: float) -> float:
    """train_log.csv에서 step에 가장 가까운 기록의 값."""
    return float(log.loc[(log.step - step).abs().idxmin(), col])


def tab_ppo_mf(A: Analyzer, agents: list[Ent], mf: Ent | None) -> None:
    """PPO-MF vs 단일 softmax PPO vs DQN: 성적·짝지은 비교, 학습 중 헤드별 엔트로피, 시드별 조건부 행동
    (results/b1_ppo_mf.md의 표를 다시 만든다; 확률적 라인 엔트로피는 tab_ppo_stochastic.md)."""
    if mf is None:
        return A.skip("tab_ppo_mf", "ppo-mf 그룹 평가 CSV 없음")
    ents = {e.key: e for e in agents + [mf]}
    order = [k for k in ["ppo", "ppo_mf", "dqn"] if k in ents]
    out = ["# 확장 B1: 행동 출력 분리 PPO (PPO-MF) vs 단일 softmax PPO vs DQN\n",
           "모두 기본 로비 1000판(seed 12345–13344, greedy), ranker 보상, 4M 스텝, 시드 5개. CI는 시드 단위(t, df = 시드 − 1). "
           "이 비교는 통계 검정 가족(tab_stat_tests.md, Holm 24개)에 넣지 않은 별도 실험이다.\n"]
    # (1) 성적
    rows = []
    for k in order:
        e = ents[k]
        g = add_game_cols(e.games)
        rows.append([e.label] + [fmt(ci_scalar(g, v, e.unit), pct) for v, _, pct in MAIN_METRICS]
                    + [" / ".join(f"{x:.3f}" for x in per_run(g, "placement"))])
    out += ["## 1. 성적\n", md_table(["정책", "평균 등수", "4등 이내", "1등", "7·8등", "시드 s0–s4 평균 등수"], rows)]
    # (2) 짝지은 비교: 시드 k끼리 같은 판의 등수 차이 (시드 짝은 임의, 판만 짝지어짐)
    prow = []
    for kb in [k for k in ["ppo", "dqn"] if k in ents]:
        ea, eb = mf, ents[kb]
        cells, means = [], []
        for ra, rb in zip(ea.runs, eb.runs):
            ga, gb = A.read(A.eval_path(ra)), A.read(A.eval_path(rb))
            m = ga[["game", "placement"]].merge(gb[["game", "placement"]], on="game", suffixes=("", "_b"))
            mm, hh = mean_ci(m.placement - m.placement_b)
            means.append(mm)
            cells.append(f"{mm:+.3f} ± {hh:.3f}" + (" *" if abs(mm) > hh else ""))
        r = one_sample_t(means)
        w = welch_t_vals(run_means(A, ea.runs), run_means(A, eb.runs))
        prow.append([f"PPO-MF − {eb.label}"] + cells + [f"{r['mean']:+.3f} ± {r['half']:.3f}",
                                                        f"t={w['t']:.2f}, df={w['df']:.1f}, p={w['p']:.2f}"])
    out += ["\n**짝지은 비교** (등수 차이, 음수 = PPO-MF가 좋음). 시드 칸 = 같은 1000판의 판별 차이 평균 ± 판 단위 95% CI"
            "(`*` = CI가 0 제외). 시드 평균 = 시드별 차이의 t CI. Welch = 시드 평균 등수끼리. 시드 k끼리의 짝은 임의다.\n",
            md_table(["비교"] + [f"s{i}" for i in range(len(mf.runs))] + ["시드 평균", "Welch"], prow)]
    # (3) 학습 중 엔트로피 (train_log.csv)
    erows = []
    for k in ["ppo", "ppo_mf"]:
        for run in ents[k].runs if k in ents else []:
            p = A.runs_dir / run / "train_log.csv"
            if not p.exists():
                continue
            log = pd.read_csv(p)
            ent = log.eps_or_entropy
            below1 = log.step[ent < 1.0]
            row = [ents[k].label, run, f"{ent.iloc[0]:.2f}", f"{_log_at(log, 'eps_or_entropy', 4e5):.2f}",
                   f"{ent.iloc[-1]:.2f}", f"{below1.iloc[0] / 1e6:.2f}M" if len(below1) else "—"]
            if "ent_line" in log.columns:
                lb = log.step[log.ent_line < 0.2]
                row += [" / ".join(f"{_log_at(log, 'ent_line', s):.2f}" for s in (5e4, 1e5, 2e5)),
                        f"{lb.iloc[0] / 1e6:.2f}M" if len(lb) else "—",
                        " / ".join(f"{log[c].iloc[-1]:.2f}" for c in ["ent_level", "ent_roll", "ent_line", "ent_loss"])]
            else:
                row += ["—", "—", "—"]
            erows.append(row)
    out += ["\n## 2. 학습 중 엔트로피 (runs/<run>/train_log.csv)\n",
            "결합 엔트로피 = 정책 엔트로피(PPO-MF는 활성 헤드 엔트로피의 합 = 96 결합분포의 엔트로피). 라인 헤드 = 6개 라인 헤드의 "
            "엔트로피(최대 ln 6 = 1.79). 4M 헤드별 = 마지막 기록의 레벨업/리롤 기준/라인/연패 헤드.\n",
            md_table(["정책", "run", "결합 첫 기록", "결합 0.4M", "결합 4M", "결합 < 1.0 도달", "라인 헤드 0.05M / 0.1M / 0.2M",
                      "라인 헤드 < 0.2 도달", "4M 헤드별 (레벨업/리롤/라인/연패)"], erows)]
    # (4) 시드별 조건부 행동
    srows, per = [], []
    for k in order:
        e = ents[k]
        d = A.decisions(e)
        if d.empty:
            continue
        pre = mat_pair_diff(d[(d.stage == 2) & d["round"].isin([1, 2, 3])].dropna(subset=["mat_bin"])).set_index("run")
        post = mat_pair_diff(d[d.stage >= 2].dropna(subset=["mat_bin"])).set_index("run")
        ev = event_study(d, "has_helper")
        af = augment_frame(A, e)
        cf = contention_frame(A, e)
        for run in e.runs:
            pr = {"key": k, "run": run, "game": 0}
            pr["mat_pre"] = pre["diff"].get(run, np.nan)
            pr["mat_post"] = post["diff"].get(run, np.nan)
            a_ = af[(af.run == run) & (af.aug == AUG_FLAGS["has_helper"])] if len(af) else af
            pr["pick"] = a_.picked.mean() if len(a_) else np.nan
            er = ev[ev.run == run] if len(ev) else ev
            s_ = event_summary(er, "game") if len(er) else None
            n_ev = s_["n_games"] if s_ else 0
            pr["did"] = s_["jump"]["mean"] if s_ and s_["jump"] is not None and n_ev >= MIN_EVENT_GAMES else np.nan
            c_ = cf[(cf.run == run) & (cf.cp == "5-1")].dropna(subset=["less"]) if len(cf) else cf
            pr["less"] = c_.less.mean() if len(c_) else np.nan
            per.append(pr)
            did_txt = (f"{100 * s_['jump']['mean']:+.1f} ± {100 * s_['jump']['half']:.1f}%p ({n_ev})"
                       if s_ and s_["jump"] is not None and n_ev >= MIN_EVENT_GAMES else f"— ({n_ev})")
            srows.append([e.label, run.split("_s")[-1].split("_")[0],
                          *(f"{100 * pr[c]:+.0f}%p" if pr[c] == pr[c] else "—" for c in ["mat_pre", "mat_post"]),
                          f"{100 * pr['pick']:.0f}%" if pr["pick"] == pr["pick"] else "—", did_txt,
                          f"{100 * pr['less']:.0f}%" if pr["less"] == pr["less"] else "—"])
    pdf = pd.DataFrame(per)
    mrows = []
    for k in order:
        sub = pdf[pdf.key == k]
        cells = []
        for c in ["mat_pre", "mat_post", "did", "less"]:
            v = sub.dropna(subset=[c])
            r = ci_scalar(v, c, "seed") if len(v) >= 2 else None
            cells.append(f"{fmt(r, True)} (시드 {len(v)}, 양수 {int((v[c] > 0).sum())})" if r is not None else "—")
        mrows.append([ents[k].label] + cells)
    out += ["\n## 3. 조건부 행동 (시드별)\n",
            "재료→캐리 = (AP≥2×AD 구간 AP 캐리 비율) − (AD≥2×AP 구간), 두 구간 모두 결정 20개 이상일 때. 첫 회전초밥 전 = 2-1~2-3. "
            "리롤 도우미 선택률 = 제시됐을 때 고른 비율(scripts/eval_augments.py). DiD = 획득 후 3결정 − 획득 전 3결정의 리롤 라인 "
            "초과분(판 단위 95% CI, 괄호 = 획득 판 수). 경합 = 5-1에서 같은 종류 안의 덜 붐비는 캐리 유형을 고른 비율(동률 제외). "
            "PPO-MF·PPO가 캐리 유형을 한쪽에 고정하면 이 비율은 경합 반응이 아니라 고정된 쪽이 덜 붐비는지로 정해진다.\n",
            md_table(["정책", "시드", "재료→캐리 (첫 회전초밥 전)", "재료→캐리 (2-1 이후)", "리롤 도우미 선택률",
                      "리롤 도우미 DiD (획득 판)", "경합: 덜 붐비는 유형"], srows),
            "\n시드 평균 ± 95% CI (DiD는 획득 판 20개 이상 시드만):\n",
            md_table(["정책", "재료→캐리 (첫 회전초밥 전)", "재료→캐리 (2-1 이후)", "리롤 도우미 DiD", "경합: 덜 붐비는 유형"], mrows)]
    A.save_md("\n".join(out), "tab_ppo_mf.md")
    A.section("추가 10. 확장 B1 행동 출력 분리 PPO (tab_ppo_mf.md)", "\n".join(out[2:]))


# ------------------------------------------------------------------ 요약
def write_summary(A: Analyzer, verdicts: dict) -> None:
    runs = A.runs
    cond = runs.groupby(["group", "algo", "reward", "lobby"]).size().reset_index(name="n") if len(runs) else runs
    lines = ["# 분석 요약 (scripts/analyze.py 자동 생성 — 해석 문장은 초안)", "",
             f"- 생성: {time.strftime('%Y-%m-%d %H:%M')}, 입력: `{A.runs_dir}` / `{A.eval_dir}`, 그림·표: `{A.out_dir}`",
             "- CI: 평균 ± 95% CI(`tftrl.stats.mean_ci`). 조건에 run(시드)이 2개 이상이면 시드 단위, 1개(봇 포함)면 판 단위. "
             "비교 문장은 Welch t검정(요약값)으로 판단하고 차이 ± 95% CI와 p를 적는다. p ≥ 0.05는 '이 표본 수로는 검출되지 "
             "않음(검정력 제한)'이다. 정책 vs 봇은 같은 판의 짝지은 차이, 다중 비교 보정(Holm)은 tab_stat_tests.md.",
             "- 연패 운영 지표는 PvP 라운드 결정 기준이다(PvE 라운드 연패 선택은 효과가 없어 제외; 모든 라운드 기준은 참고 열).",
             "- run 구성: " + (", ".join(f"{r.group}/{r.algo}/{r.reward}/{r.lobby} ×{r.n}" for r in cond.itertuples())
                               if len(cond) else "없음"), ""]
    if verdicts:
        lines += ["## 판정 초안: 증강에 맞춰 운영을 바꾸는가", ""]
        lines += [f"- {ALGO_KO.get(k, k)}, {aug}: {v}" for (k, aug), v in verdicts.items()]
        lines += ["- 한계: 증강 제시 목록·경합은 evaluate.py 결정 로그에 없어 scripts/eval_augments.py(<run>__augments.csv)·"
                  "scripts/eval_contention.py(<run>__contention.csv) 결과가 있을 때만 분석한다.", ""]
    lines += A.sections
    lines += ["## 생성물", "", ", ".join(A.outputs) or "없음", "", "## 로그 (건너뛴 분석 포함)", ""]
    lines += [f"- {m}" for m in A.logs]
    # 사람이 다듬은 해석(MANUAL_BEGIN~MANUAL_END)은 다시 생성해도 맨 위에 보존한다.
    manual = ""
    if A.summary_path.exists():
        old = A.summary_path.read_text(encoding="utf-8")
        if MANUAL_BEGIN in old and MANUAL_END in old:
            manual = old[old.index(MANUAL_BEGIN):old.index(MANUAL_END) + len(MANUAL_END)] + "\n\n---\n\n"
    A.summary_path.parent.mkdir(parents=True, exist_ok=True)
    A.summary_path.write_text(manual + "\n".join(lines) + "\n", encoding="utf-8")


MANUAL_BEGIN, MANUAL_END = "<!-- 수동 해석 시작 -->", "<!-- 수동 해석 끝 -->"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--eval", default="results/eval")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--summary", default="results/summary.md")
    ap.add_argument("--policy-games", type=int, default=100,
                    help="PPO 확률적 정책 라인 엔트로피 표의 run당 판 수 (0 = 건너뜀; runs/<run>/model.pt 필요)")
    args = ap.parse_args(argv)
    setup_style()
    A = Analyzer(Path(args.runs), Path(args.eval), Path(args.out), Path(args.summary))
    agents, bots = A.agents(), A.bots()
    mf = A.mf_agent()
    fig_learning_curves(A)
    fig_main_bars(A, agents + ([mf] if mf else []), bots + A.bots(BASELINE_BOTS))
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
    tab_contention_material(A, agents, bots)
    tab_contention_all(A)
    fig_kind_contention(A)
    tab_env_iterations(A, agents, verdicts)
    fig_ppo_entropy(A)
    tab_ppo_stochastic(A, args.policy_games)
    fig_augment_choice(A, agents, bots)
    tab_stat_tests(A)
    tab_ppo_mf(A, agents, mf)
    write_summary(A, verdicts)
    print(f"[analyze] {len(A.outputs)}개 생성 → {A.out_dir}, 요약 → {A.summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
