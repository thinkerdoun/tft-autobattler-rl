"""v1(main 실험) 대 v2(환경 v2 재실험) 비교표 — 평가 CSV에서 직접 계산한다.

    uv run python scripts/compare_v1_v2.py [--v1 results/eval] [--v2 results/v2/eval] [--out results/v2/v1_vs_v2_tables.md]

v1 run = main_<algo>_s<seed>_ranker, v2 run = v2_main_<algo>_s<seed>_ranker(있는 시드만), 봇 = bot_<name>.
v2.1: `--v2 results/v21/eval --v2-prefix v21_main --v2-name v2.1 --out results/v21/v1_vs_v21_tables.md`.
각 환경의 봇은 그 환경에서 평가한 것이다(같은 시드 12345–13344, 기본 로비 1000판). 두 환경은 규칙과 상대 봇의 세기가
다르므로 "v2 − v1 평균 등수"는 실력 차이가 아니라 각 환경 로비 안에서의 상대 위치 차이다. 그래서 주 비교는
환경 안의 짝지은 비교(같은 판의 에이전트 − 봇)이고, 환경 사이 비교는 시드 단위 Welch로 따로 적는다.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tftrl.stats import mean_ci, one_sample_t, welch_t

ALGOS = {"dqn": "DQN", "ppo": "PPO"}
BOTS = ["fasthv", "fourcost", "reroll", "highvalue", "adaptive_rv2"]
BOT_KO = {"fasthv": "빠른고밸류봇", "fourcost": "4코봇", "reroll": "리롤봇", "highvalue": "고밸류봇",
          "adaptive_rv2": "적응형 봇(rv2)", "random": "랜덤봇"}
LEVEL_POINTS = [(2, 1), (3, 2), (4, 1), (4, 2), (5, 1), (5, 2), (6, 1)]
AUGS = ["목돈", "급성장", "이자 확장", "금고", "재료 꾸러미", "완성품", "강화", "약화", "리롤 도우미", "상징", "전리품",
        "황금 아이템", "패배의 미학", "큰 그림", "리롤 뭉치"]


def ci(vals, pct=False, digits=2) -> str:
    vals = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return "—"
    m, h = mean_ci(vals)
    if pct:
        return f"{100 * m:.1f}% ± {100 * h:.1f}%p"
    return f"{m:.{digits}f} ± {h:.{digits}f}"


def welch_str(a, b, pct=False) -> str:
    if len(a) < 2 or len(b) < 2:
        return "—"
    w = welch_t(a, b)
    s = 100 if pct else 1
    unit = "%p" if pct else ""
    verdict = "검출" if w["p"] < 0.05 else "검출되지 않음"
    return f"{s * w['diff']:+.2f}{unit} ± {s * w['half']:.2f}{unit} (p = {w['p']:.3f}, {verdict})"


def md(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


class Env:
    def __init__(self, name: str, eval_dir: Path, prefix: str):
        self.name, self.dir, self.prefix = name, eval_dir, prefix

    def runs(self, algo: str) -> list[str]:
        return [f"{self.prefix}_{algo}_s{s}_ranker" for s in range(5)
                if (self.dir / f"{self.prefix}_{algo}_s{s}_ranker.csv").exists()]

    def games(self, tag: str) -> pd.DataFrame:
        return pd.read_csv(self.dir / f"{tag}.csv")

    def decisions(self, tag: str) -> pd.DataFrame:
        return pd.read_csv(self.dir / f"{tag}_decisions.csv")

    def augments(self, tag: str) -> pd.DataFrame | None:
        p = self.dir / f"{tag}__augments.csv"
        return pd.read_csv(p) if p.exists() else None


def placement_rows(envs: list[Env]) -> tuple[list, list]:
    rows, tests = [], []
    for algo, label in ALGOS.items():
        per_env = {}
        for e in envs:
            runs = e.runs(algo)
            g = [e.games(r) for r in runs]
            per_env[e.name] = {k: [f(x) for x in g] for k, f in {
                "mean": lambda x: x.placement.mean(), "top4": lambda x: (x.placement <= 4).mean(),
                "win": lambda x: (x.placement == 1).mean(), "bot2": lambda x: (x.placement >= 7).mean()}.items()}
            seeds = ", ".join(f"{m:.2f}" for m in per_env[e.name]["mean"])
            rows.append([f"{label} {e.name}", len(runs), ci(per_env[e.name]["mean"]), ci(per_env[e.name]["top4"], True),
                         ci(per_env[e.name]["win"], True), ci(per_env[e.name]["bot2"], True), seeds])
        a, b = per_env[envs[1].name], per_env[envs[0].name]
        tests.append([label, welch_str(a["mean"], b["mean"]), welch_str(a["top4"], b["top4"], True),
                      welch_str(a["win"], b["win"], True), welch_str(a["bot2"], b["bot2"], True)])
    for e in envs:
        for b in BOTS:
            p = e.dir / f"bot_{b}.csv"
            if not p.exists():
                continue
            x = pd.read_csv(p).placement
            rows.append([f"{BOT_KO[b]} {e.name}", "판 1000", ci(x.tolist()), f"{100 * (x <= 4).mean():.1f}%",
                         f"{100 * (x == 1).mean():.1f}%", f"{100 * (x >= 7).mean():.1f}%", "—"])
    return rows, tests


def paired_rows(envs: list[Env]) -> list:
    rows = []
    for algo, label in ALGOS.items():
        for b in BOTS:
            cells = [f"{label} − {BOT_KO[b]}"]
            for e in envs:
                bp = e.dir / f"bot_{b}.csv"
                runs = e.runs(algo)
                if not bp.exists() or not runs:
                    cells.append("—")
                    continue
                bot = pd.read_csv(bp)[["seed", "placement"]].rename(columns={"placement": "bot"})
                diffs, neg = [], 0
                for r in runs:
                    m = e.games(r)[["seed", "placement"]].merge(bot, on="seed")
                    d = (m.placement - m.bot).to_numpy(dtype=float)
                    diffs.append(d.mean())
                    mm, hh = mean_ci(d)
                    neg += (mm + hh) < 0
                t = one_sample_t(diffs)
                cells.append(f"{t['mean']:+.2f} ± {t['half']:.2f} (p = {t['p']:.3f}; 판 단위 CI < 0 시드 {neg}/{len(runs)})")
            rows.append(cells)
    return rows


def level_rows(envs: list[Env]) -> list:
    rows = []
    for algo, label in ALGOS.items():
        for e in envs:
            per = {pt: [] for pt in LEVEL_POINTS}
            gold34 = []
            for r in e.runs(algo):
                d = e.decisions(r)
                d = d[d.phase == "ROUND"]
                first = d.groupby(["game", "stage", "round"]).first().reset_index()
                for pt in LEVEL_POINTS:
                    s = first[(first.stage == pt[0]) & (first["round"] == pt[1])]
                    per[pt].append(s.level.mean())
                gold34.append(first[first.stage.isin([3, 4])].gold.mean())
            rows.append([f"{label} {e.name}"] + [ci(per[pt]) for pt in LEVEL_POINTS] + [ci(gold34, digits=1)])
    for e in envs:
        for b in ("fasthv", "fourcost"):
            p = e.dir / f"bot_{b}_decisions.csv"
            if not p.exists():
                continue
            d = pd.read_csv(p)
            first = d[d.phase == "ROUND"].groupby(["game", "stage", "round"]).first().reset_index()
            rows.append([f"{BOT_KO[b]} {e.name}"]
                        + [f"{first[(first.stage == s) & (first['round'] == r)].level.mean():.2f}" for s, r in LEVEL_POINTS]
                        + [f"{first[first.stage.isin([3, 4])].gold.mean():.1f}"])
    return rows


def augment_rates(e: Env, tag: str) -> dict[str, float]:
    a = e.augments(tag)
    if a is None:
        return {}
    offered, chosen = {n: 0 for n in AUGS}, {n: 0 for n in AUGS}
    for k in ("21", "32", "42"):
        sub = a.dropna(subset=[f"chosen_{k}"])
        for offers, ch in zip(sub[f"offers_{k}"], sub[f"chosen_{k}"]):
            for n in str(offers).split(";"):
                offered[n] += 1
            chosen[ch] += 1
    return {n: chosen[n] / offered[n] if offered[n] else float("nan") for n in AUGS}


def augment_rows(envs: list[Env]) -> tuple[list, list]:
    rates = {}
    for algo in ALGOS:
        for e in envs:
            rates[(algo, e.name)] = [augment_rates(e, r) for r in e.runs(algo)]
    rows, tests = [], []
    for n in AUGS:
        row = [n]
        for algo in ALGOS:
            for e in envs:
                row.append(ci([r[n] for r in rates[(algo, e.name)] if n in r], True))
        rows.append(row)
    for algo, label in ALGOS.items():
        a = [r["패배의 미학"] for r in rates[(algo, envs[1].name)] if r]
        b = [r["패배의 미학"] for r in rates[(algo, envs[0].name)] if r]
        tests.append([label, welch_str(a, b, True)])
    return rows, tests


def diversity_rows(envs: list[Env]) -> list:
    rows = []
    for algo, label in ALGOS.items():
        for e in envs:
            top, n5, ent, lines = [], [], [], []
            for r in e.runs(algo):
                g = e.games(r)
                share = (g.final_line + "-" + g.final_dmg).value_counts(normalize=True)
                top.append(share.iloc[0])
                n5.append(int((share >= 0.05).sum()))
                ent.append(float(-(share * np.log(share)).sum()))
                lines.append(f"{share.index[0]} {100 * share.iloc[0]:.0f}%")
            rows.append([f"{label} {e.name}", ci(top, True), ci(n5, digits=1), ci(ent), "; ".join(lines)])
    return rows


def length_rows(envs: list[Env]) -> list:
    """에이전트가 마지막으로 결정한 라운드(= 탈락 직전 또는 게임 종료 직전 라운드)의 중앙값, 순위별."""
    rows = []
    for algo, label in ALGOS.items():
        for e in envs:
            last = []
            for r in e.runs(algo):
                d = e.decisions(r)
                g = e.games(r)[["game", "placement"]]
                lr = d.groupby("game")[["stage", "round"]].last().reset_index().merge(g, on="game")
                last.append(lr)
            lr = pd.concat(last)
            idx = lr.stage * 10 + lr["round"]

            def med(mask):
                v = np.sort(idx[mask].to_numpy())
                return f"{v[(len(v) - 1) // 2] // 10}-{v[(len(v) - 1) // 2] % 10}" if len(v) else "—"
            rows.append([f"{label} {e.name}", med(lr.placement >= 7), med(lr.placement.between(5, 6)),
                         med(lr.placement.between(2, 4)), med(lr.placement == 1), med(lr.placement > 0)])
    return rows


def loss_streak_rows(envs: list[Env]) -> list:
    rows = []
    for algo, label in ALGOS.items():
        for e in envs:
            use = [(e.games(r).n_loss_mode_rounds > 0).mean() for r in e.runs(algo)]
            rows.append([f"{label} {e.name}", ci(use, True)])
    return rows


def round_choice_rows(envs: list[Env]) -> list:
    """ROUND 결정 단위: PvE(스테이지 1, x-7)·PvP 라운드의 연패 운영 선택률과 라벨 변경률
    (같은 판의 연속 ROUND 결정 중 라인 = 종류 × 캐리 유형이 바뀐 비율). 시드 단위 CI."""
    rows = []
    for algo, label in ALGOS.items():
        for e in envs:
            pve, pvp, n_pve, change = [], [], 0, []
            for r in e.runs(algo):
                d = e.decisions(r)
                d = d[d.phase == "ROUND"]
                is_pve = (d.stage == 1) | (d["round"] == 7)
                pve.append(d.chosen_loss_mode[is_pve].mean())
                pvp.append(d.chosen_loss_mode[~is_pve].mean())
                n_pve += int(d.chosen_loss_mode[is_pve].sum())
                line = d.chosen_line.astype(str) + d.chosen_dmg.astype(str)
                same = d.game.eq(d.game.shift())
                change.append(((line != line.shift()) & same).sum() / same.sum())
            rows.append([f"{label} {e.name}", ci(pve, True), n_pve, ci(pvp, True), ci(change, True)])
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v1", default="results/eval")
    ap.add_argument("--v2", default="results/v2/eval")
    ap.add_argument("--out", default="results/v2/v1_vs_v2_tables.md")
    ap.add_argument("--v2-name", default="v2", help="비교 환경 이름(v2.1이면 v2.1)")
    ap.add_argument("--v2-prefix", default="v2_main", help="비교 환경 run 접두어(v2.1이면 v21_main)")
    args = ap.parse_args(argv)
    n2 = args.v2_name
    envs = [Env("v1", Path(args.v1), "main"), Env(n2, Path(args.v2), args.v2_prefix)]
    what = ("환경 v2(브랜치 env-v2)" if n2 == "v2"
            else f"환경 {n2}(`TFTRL_ENV_VERSION=3` = v2 + PvE 라운드 연패 운영 금지)")
    cmd = " ".join(["uv run python scripts/compare_v1_v2.py"] + (argv if argv is not None else sys.argv[1:]))
    L = [f"# v1 대 {n2} 비교표 (자동 생성: `{cmd}`)\n",
         f"v1 = main 실험(환경 v1, 커밋 bf3715e 계열), {n2} = {what}. 둘 다 4M 스텝, n_envs 8, 랭커식 보상, 기본 로비 "
         "학습, 평가 = 기본 로비 1000판(seed 12345–13344, greedy). CI = 95% t 구간(에이전트는 시드 단위, 봇은 판 단위). "
         "사용 시드: " + ", ".join(f"{e.name} {ALGOS[a]} {len(e.runs(a))}개" for e in envs for a in ALGOS) + ".\n"]
    rows, tests = placement_rows(envs)
    L.append("## 1. 평균 등수와 순위 분포 (각 환경의 로비 안에서)\n")
    L.append(md(["정책", "시드", "평균 등수", "4등 이내", "1등", "7·8등", "시드별 평균 등수"], rows))
    L.append(f"\n환경 사이 차이({n2} − v1, 시드 단위 Welch). 상대 봇이 다르므로 실력 비교가 아니라 로비 안 위치의 차이다.\n")
    L.append(md(["알고리즘", "평균 등수", "4등 이내", "1등", "7·8등"], tests))
    L.append("\n## 2. 같은 판 짝지은 비교: 에이전트 − 봇 (각 환경 안, 음수 = 에이전트가 좋음, 시드 단위 t)\n")
    L.append(md(["비교", "v1", n2], paired_rows(envs)))
    L.append("\n## 3. 레벨 곡선과 골드 (라운드 첫 결정 시점 평균 레벨, 행동 전; 에이전트는 시드 단위 CI)\n")
    L.append(md(["정책"] + [f"{s}-{r}" for s, r in LEVEL_POINTS] + ["스테이지 3–4 평균 골드"], level_rows(envs)))
    L.append("\n## 4. 증강 선택률 (제시됐을 때 고른 비율, 시드 단위 CI)\n")
    arows, atests = augment_rows(envs)
    L.append(md(["증강"] + [f"{ALGOS[a]} {e.name}" for a in ALGOS for e in envs], arows))
    L.append(f"\n패배의 미학 선택률 차이({n2} − v1, 시드 단위 Welch):\n")
    L.append(md(["알고리즘", "차이"], atests))
    L.append("\n## 5. 덱 다양성 (최종 라인 = 종류 × 캐리 유형 6종, run별 1000판; 시드 단위 CI)\n")
    L.append(md(["정책", "최다 라인 비율", "5% 이상 라인 수", "최종 라인 엔트로피 (nats, 최대 1.79)", "run별 최다 라인"],
                diversity_rows(envs)))
    L.append("\n## 6. 게임 길이: 에이전트 마지막 결정 라운드 중앙값 (순위별)\n")
    L.append(md(["정책", "7·8등", "5·6등", "2–4등", "1등", "전체"], length_rows(envs)))
    L.append("\n## 7. 연패 운영(어느 라운드든 loss_mode)을 쓴 판 비율\n")
    L.append(md(["정책", "판 비율"], loss_streak_rows(envs)))
    L.append("\n## 8. 라운드 결정 단위: PvE·PvP 연패 운영 선택률과 라벨 변경률 (결정 로그, 시드 단위 CI)\n")
    L.append("PvE = 스테이지 1과 x-7 라운드. 라벨 변경률 = 같은 판의 연속 ROUND 결정 중 라인(종류 × 캐리 유형 6개)이 바뀐 비율.\n")
    L.append(md(["정책", "PvE 연패 선택률", "PvE 연패 선택 수(전 시드)", "PvP 연패 선택률", "라벨 변경률"], round_choice_rows(envs)))
    text = "\n".join(L) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
