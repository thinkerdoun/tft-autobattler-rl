"""밸런스 검증 (spec §6·§10.0, plan Task 6·11b): 8명 전원 봇 대전 → results/balance_report.md.

2차(Task 11b, 메타 반영): 로비 = 에이전트 자리(0번)에 라인 봇 4종을 판마다 번갈아 + 기본 로비 7명(bots.DEFAULT_LOBBY).
게이트 = 라인 봇 4종 평균 등수가 모두 [4.0, 5.0], 최고−최저 ≤ 0.6. 1차 리포트(Task 6)는 커밋 62882e8의 스크립트로 재현.

사용: uv run python scripts/balance_check.py --games 2000 --seed 0 [--win-k 3] [--set NAME=VALUE ...]
`--set`은 config 상수를 실행 중에만 덮어쓴다(튜닝 탐색용, 예: --set SHOP_DILUTION_ENABLED=False, --set ENV_VERSION=1).
v2 게이트(G1, env v2 spec)용으로 PvE 승률, 판당 재료 수, 2-1 2성 보유율도 잰다(항목 8–10).
"""
import argparse
import ast
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tftrl import config
from tftrl.actions import Phase
from tftrl.augments import AUGMENT_BY_NAME, AUGMENTS, active_augments, scaled
from tftrl.board import board_power, cc_reduction
from tftrl.bots import DEFAULT_LOBBY, LINE_BOT_NAMES, make_bots
from tftrl.combat import resolve_pvp, win_prob
from tftrl.items import Item
from tftrl.lobby import AUGMENT_ROUNDS, SCHEDULE, Lobby
import tftrl.lobby as lobby_mod
from tftrl.board import board_units
from tftrl.player import apply_augment
from tftrl.stats import mean_ci

_CUR = None  # 이 프로세스에서 진행 중인 InstrumentedLobby (PvE 계측용)
_orig_resolve_pve = lobby_mod.resolve_pve


def _resolve_pve_rec(p, sr, k, rng):
    n0 = len(p.components)
    won = _orig_resolve_pve(p, sr, k, rng)
    lob = _CUR
    if lob is not None and lob.record:
        got = len(p.components) - n0
        lob.comp[p.pid]["pve"] += got
        lob.pve.append((p.pid, sr, bool(won), got))
        if sr == (4, 7):
            lob.comp_at_47[p.pid] = sum(lob.comp[p.pid].values())
    return won


lobby_mod.resolve_pve = _resolve_pve_rec

LINE_BOTS = list(LINE_BOT_NAMES)  # reroll, fourcost, highvalue, fasthv
BOT_LABEL = {"reroll": "리롤봇", "fourcost": "4코봇", "highvalue": "고밸류봇", "fasthv": "빠른고밸류봇", "random": "랜덤봇"}


def balance_lobby(g: int) -> list[str]:
    """0번 좌석(에이전트 자리) = 라인 봇 4종을 판마다 번갈아, 나머지 7명 = 기본 로비."""
    return [LINE_BOTS[g % len(LINE_BOTS)]] + DEFAULT_LOBBY
REAL_ELIM = {8: (5, 1), 5: (5, 5), 4: (6, 1), 1: (6, 5)}  # 실제 TFT 순위별 탈락(우승 확정) 라운드 중앙값
STD_CURVE = {(2, 1): 4, (2, 5): 5, (3, 2): 6, (3, 5): 7, (4, 2): 8, (5, 2): 9}
RATIO_BINS = [(1.0, 1.2), (1.2, 1.5), (1.5, 2.0), (2.0, float("inf"))]
ROUND_IDX = {(s, r): i for i, (s, r, _) in enumerate(SCHEDULE)}
END_WINDOW = (ROUND_IDX[(6, 2)], ROUND_IDX[(7, 1)])
TIER_LABEL = {0: "실버", 1: "골드", 2: "프리즘"}
ECON_AUGS = ["목돈", "급성장", "이자 확장", "금고", "리롤 뭉치"]  # spec §5.6 성격 "경제"
GATE = (4.0, 5.0)
GATE_SPREAD = 0.6
CONDITIONS = [
    ("리롤 도우미 + AP 딜템 2", {"aug": "리롤 도우미", "items": [Item.AP_CARRY_ITEM] * 2}, False),
    ("이자 확장 + 재료 0", {"aug": "이자 확장"}, True),
    ("리롤 뭉치", {"aug": "리롤 뭉치"}, False),
]


class InstrumentedLobby(Lobby):
    """기록용 로비. forced[pid] = {"aug": 2-1 강제 증강(골드), "items": 2-1 지급 완성템, "tier": 모든 증강 등급 강제},
    no_items의 플레이어는 결정 직전마다 재료·완성템을 잃는다(아이템 없는 조건)."""

    def __init__(self, policies, rng, win_k, forced=None, no_items=(), record=False):
        self.forced = forced or {}
        self.no_items = set(no_items)
        self.record = record
        self.elim_round: dict[int, tuple[int, int]] = {}
        self.levels: list[tuple[int, int, int, int]] = []  # (pid, stage, round, level)
        self.fights: list[tuple[float, bool]] = []  # (강한 쪽 파워 / 약한 쪽 파워, 강한 쪽 승리)
        self.pve: list[tuple[int, tuple[int, int], bool, int]] = []  # (pid, 라운드, 승리, 받은 재료 수)
        self.comp = {pid: {"pve": 0, "carousel": 0, "aug": 0} for pid in range(len(policies))}
        self.comp_at_47: dict[int, int] = {}  # 4-7 PvE 직후 누적 재료 수(그때 생존자)
        self.two_star_21: list[tuple[int, bool]] = []  # 2-1 PvP 시점 (pid, 보드에 2성 이상 있음)
        super().__init__(policies, rng, win_k=win_k)

    def _carousel(self, alive):
        n0 = {p.pid: len(p.components) for p in alive}
        yield from super()._carousel(alive)
        for p in alive:
            self.comp[p.pid]["carousel"] += len(p.components) - n0[p.pid]

    def _augment_round(self, alive, tier):
        n0 = {p.pid: len(p.components) for p in alive}
        yield from self._augment_round_inner(alive, tier)
        for p in alive:
            self.comp[p.pid]["aug"] += len(p.components) - n0[p.pid]

    def _augment_round_inner(self, alive, tier):
        first = (self.stage, self.round) == AUGMENT_ROUNDS[0]
        for p in alive:
            f = self.forced.get(p.pid, {})
            if first and "aug" in f:
                apply_augment(p, AUGMENT_BY_NAME[f["aug"]], 1, self.rng)
                p.items.extend(f.get("items", []))
                continue
            t = f.get("tier", tier)
            held = {aug.id for aug, _ in p.augments}
            avail = [aug for aug in active_augments() if aug.id not in held]
            picks = [avail[int(i)] for i in self.rng.choice(len(avail), size=3, replace=False)]
            a = yield from self._decide(p, Phase.AUGMENT, {"offers": [scaled(aug, t) for aug in picks], "tier": t})
            apply_augment(p, picks[a], t, self.rng)

    def _decide(self, p, phase, extra):
        if p.pid in self.no_items:
            p.components.clear()
            p.items.clear()
        return (yield from super()._decide(p, phase, extra))

    def run_pvp(self, stage):
        alive = self._alive()
        if self.record:
            self.levels.extend((p.pid, stage, self.round, p.level) for p in alive)
            if (stage, self.round) == (2, 1):
                self.two_star_21.extend((p.pid, any(s >= 2 for _, s in board_units(p))) for p in alive)
        order = [alive[int(i)] for i in self.rng.permutation(len(alive))]
        for i in range(0, len(order) - 1, 2):
            self._fight(order[i], order[i + 1], stage, False)
        if len(order) % 2 == 1 and len(order) > 1:
            others = order[:-1]
            self._fight(order[-1], others[int(self.rng.integers(0, len(others)))], stage, True)

    def _fight(self, a, b, stage, ghost):
        if self.record:
            pa = board_power(a) * (1 - cc_reduction(b))
            pb = board_power(b) * (1 - cc_reduction(a))
        w = resolve_pvp(a, b, stage, self.win_k, self.rng, ghost=ghost)
        if self.record and min(pa, pb) > 0:
            self.fights.append((max(pa, pb) / min(pa, pb), (w == a.pid) == (pa >= pb)))

    def resolve_eliminations(self, start_hp):
        dead = super().resolve_eliminations(start_hp)
        for pid in dead:
            self.elim_round[pid] = (self.stage, self.round)
        return dead


def run_game(job):
    key, seed, g, names, win_k, forced, no_items, record, overrides = job
    for name, value in overrides.items():
        setattr(config, name, value)
    global _CUR
    rng = np.random.default_rng([seed, _key_seed(key), g])
    t0 = time.perf_counter()
    lob = InstrumentedLobby(make_bots(names), rng, win_k, forced, no_items, record)
    _CUR = lob
    placements = lob.run_to_end()
    dt = time.perf_counter() - t0
    end = (lob.stage, lob.round)
    elim = {pid: lob.elim_round.get(pid, end) for pid in range(len(names))}
    return key, {"placements": placements, "elim": elim, "end": end, "levels": lob.levels,
                 "fights": lob.fights, "time": dt, "names": names, "pve": lob.pve, "comp": lob.comp,
                 "comp_at_47": lob.comp_at_47, "two_star_21": lob.two_star_21}


def _key_seed(key) -> int:
    """실험 키 → 정수 (프로세스마다 달라지는 str hash 대신 repr 문자 합으로 고정)."""
    return sum((i + 1) * ord(ch) for i, ch in enumerate(repr(key))) % (2 ** 31)


# ------------------------------------------------------------------ 실행 계획
def build_jobs(args, overrides):
    jobs = []
    n = args.games
    m = max(1, n // 4)
    ks = [args.win_k] + [k for k in (2.0, 3.0, 4.0) if k != args.win_k]
    for k in ks:
        for g in range(n):
            jobs.append((("main", k), args.seed, g, balance_lobby(g), k, {}, (), True, overrides))
    n_seats = len(balance_lobby(0))
    for aug in AUGMENTS:
        for g in range(m):
            seat = g % n_seats
            jobs.append((("aug", aug.name, seat), args.seed, g, balance_lobby(g // n_seats), args.win_k,
                         {seat: {"aug": aug.name}}, (), False, overrides))
    for tier in (0, 1, 2):
        for g in range(m):
            seat = g % n_seats
            jobs.append((("tier", tier, seat), args.seed, g, balance_lobby(g // n_seats), args.win_k,
                         {seat: {"tier": tier}}, (), False, overrides))
    for ci, (_, forced, no_items) in enumerate(CONDITIONS):
        for bot in LINE_BOTS:
            for g in range(m):
                jobs.append((("cond", ci, bot), args.seed, g, [bot] + DEFAULT_LOBBY, args.win_k,
                             {0: forced}, (0,) if no_items else (), False, overrides))
    return jobs


# ------------------------------------------------------------------ 집계
def fmt_sr(idx: float) -> str:
    s, r, _ = SCHEDULE[int(idx)]
    return f"{s}-{r}"


def ci_str(vals) -> str:
    m, h = mean_ci(vals)
    return f"{m:.2f} ± {h:.2f}"


def main_stats(results):
    by_bot = defaultdict(list)
    by_seat0 = defaultdict(list)
    by_place = defaultdict(list)
    ends, times = [], []
    levels = defaultdict(list)
    fights = []
    for r in results:
        names = r["names"]
        for pid, place in r["placements"].items():
            by_bot[names[pid]].append(place)
            if pid == 0:
                by_seat0[names[pid]].append(place)
            by_place[place].append(ROUND_IDX[r["elim"][pid]])
        ends.append(ROUND_IDX[r["end"]])
        times.append(r["time"])
        for pid, s, rn, lvl in r["levels"]:
            if (s, rn) in STD_CURVE:
                levels[(names[pid], (s, rn))].append(lvl)
        fights.extend(r["fights"])
    ends = np.array(ends)
    in_window = float(np.mean((ends >= END_WINDOW[0]) & (ends <= END_WINDOW[1])))
    med = {pl: int(np.percentile(v, 50, method="lower")) for pl, v in by_place.items()}
    return {"by_bot": by_bot, "by_seat0": by_seat0, "med": med, "in_window": in_window, "ends": ends, "times": times,
            "levels": levels, "fights": fights}


def report(args, overrides, grouped, wall, plain_ms):
    k0 = args.win_k
    ms = {k: main_stats(grouped[("main", k)]) for k in sorted({key[1] for key in grouped if key[0] == "main"})}
    m0 = ms[k0]
    L = []
    w = L.append
    w(f"# 밸런스 검증 리포트 — ENV_VERSION={config.ENV_VERSION} (봇 대전, spec §6·§10.0 / env v2 spec G1)\n")
    w(f"- 명령: `uv run python scripts/balance_check.py --games {args.games} --seed {args.seed} --win-k {k0:g}"
      + "".join(f" --set {n}={v!r}" for n, v in overrides.items()) + "`")
    w(f"- 로비: 0번 좌석 = {LINE_BOTS}를 판마다 번갈아 + 기본 로비 {DEFAULT_LOBBY} (봇 파워 노이즈 없음)")
    w(f"- 전체 실행 시간 {wall:.0f}s (병렬 {args.workers} 프로세스)\n")
    w("## 현재 수치 설정\n")
    for name in ["COST_POWER", "STAR_MULT", "REROLL_3STAR_BONUS", "FIT_BONUS", "SYNERGY_PER_UNIT", "SYNERGY_CAP",
                 "FRONTLINE_WEIGHTS", "FRONTLINE_BASE", "FRONTLINE_PER_POINT", "CC_PER_STAR", "CC_CAP",
                 "WIN_K", "LOSS_RATIO_EXP", "PVE_POWER", "SHOP_DILUTION_ENABLED", "ENV_VERSION", "PVE_POWER_V2",
                 "LOSS_SURVIVOR_BASE_V2", "PAIR_BUY_MAX_STAGE"]:
        w(f"- `{name}` = `{getattr(config, name, None)!r}`")
    w("")

    # 1
    w(f"## 1. 봇 유형별 평균 등수 ± 95% CI (k={k0:g}, {args.games}판)\n")
    w(f"| 봇 | 전체 좌석 평균 등수 (표본) | 게이트 [{GATE[0]:g}, {GATE[1]:g}] | 0번 좌석만 (표본) |")
    w("|---|---|---|---|")
    gate_ok = True
    means = {}
    for bot in LINE_BOTS:
        m, h = mean_ci(m0["by_bot"][bot])
        means[bot] = m
        ok = GATE[0] <= m <= GATE[1]
        gate_ok &= ok
        w(f"| {BOT_LABEL[bot]} | {m:.2f} ± {h:.2f} ({len(m0['by_bot'][bot])}) | {'통과' if ok else '미달'} | "
          f"{ci_str(m0['by_seat0'][bot])} ({len(m0['by_seat0'][bot])}) |")
    spread = max(means.values()) - min(means.values())
    gate_ok &= spread <= GATE_SPREAD
    w(f"\n최고−최저 = {spread:.2f} (기준 ≤ {GATE_SPREAD:g})\n")
    w(f"**게이트: {'통과' if gate_ok else '미달'}**\n")

    # 2
    m = max(1, args.games // 4)
    w(f"## 2. 증강 강제 시 평균 등수 (강제 대상 = 8개 좌석을 돌아가며, 조건당 {m}판)\n")
    base_m, base_h = mean_ci([x for b in LINE_BOTS for x in m0["by_bot"][b]])
    w(f"기준선(강제 없음, 라인 봇 전체): {base_m:.2f} ± {base_h:.2f}\n")
    w("### 2a. 증강별 (2-1에 골드 등급으로 강제, 3-2·4-2는 평소대로)\n")
    w("| 증강 | 성격 | 평균 등수 |")
    w("|---|---|---|")
    aug_means = {}
    for aug in AUGMENTS:
        vals = [r["placements"][key[2]] for key in grouped if key[:2] == ("aug", aug.name)
                for r in grouped[key]]
        aug_means[aug.name] = mean_ci(vals)[0]
        kind = "경제" if aug.name in ECON_AUGS else "혼합" if "hybrid" in aug.tags else "전투"
        w(f"| {aug.name} | {kind} | {ci_str(vals)} |")
    econ = [aug_means[a] for a in ECON_AUGS]
    econ4 = [aug_means[a] for a in ECON_AUGS if a != "이자 확장"]
    w(f"\n경제 증강 평균 등수 최대−최소: 5종 {max(econ) - min(econ):.2f}, 이자 확장 제외 4종 "
      f"{max(econ4) - min(econ4):.2f} (기준 ≤ 0.5)\n")
    w("### 2b. 등급별 (강제 대상의 3번 증강 모두 해당 등급)\n")
    w("| 등급 | 평균 등수 |")
    w("|---|---|")
    for tier in (0, 1, 2):
        vals = [r["placements"][key[2]] for key in grouped if key[:2] == ("tier", tier) for r in grouped[key]]
        w(f"| {TIER_LABEL[tier]} | {ci_str(vals)} |")
    w("")

    # 3
    w(f"## 3. 조건별 최적 라인 (0번 좌석 = 시험 봇, 나머지 7명 = 기본 로비 {DEFAULT_LOBBY}, 조건·봇당 {m}판)\n")
    w("| 조건 | " + " | ".join(BOT_LABEL[b] for b in LINE_BOTS) + " | 최적 |")
    w("|---|" + "---|" * (len(LINE_BOTS) + 1))
    bests = []
    for ci, (label, _, _) in enumerate(CONDITIONS):
        cells, means = [], {}
        for bot in LINE_BOTS:
            vals = [r["placements"][0] for r in grouped[("cond", ci, bot)]]
            means[bot] = mean_ci(vals)[0]
            cells.append(ci_str(vals))
        best = min(means, key=means.get)
        bests.append(best)
        w(f"| {label} | " + " | ".join(cells) + f" | {BOT_LABEL[best]} |")
    w(f"\n조건별 최적 라인이 서로 다른가: **{'예' if len(set(bests)) > 1 else '아니오'}** "
      f"({', '.join(BOT_LABEL[b] for b in bests)})\n")

    # 4
    w(f"## 4. 순위별 탈락 라운드 중앙값 (k={k0:g}; 우승은 2등 탈락 = 우승 확정 라운드)\n")
    w("| 순위 | " + " | ".join(str(p) for p in range(8, 0, -1)) + " |")
    w("|---|" + "---|" * 8)
    w("| 시뮬레이터 | " + " | ".join(fmt_sr(m0["med"][p]) for p in range(8, 0, -1)) + " |")
    w("| 실제 TFT | " + " | ".join(f"{REAL_ELIM[p][0]}-{REAL_ELIM[p][1]}" if p in REAL_ELIM else "" for p in
                                    range(8, 0, -1)) + " |")
    w(f"\n6-2 ~ 7-1 사이 종료 비율: **{m0['in_window']:.0%}** (종료 라운드 중앙값 "
      f"{fmt_sr(np.percentile(m0['ends'], 50, method='lower'))}, 7-6까지 간 판 {np.mean(m0['ends'] == ROUND_IDX[(7, 6)]):.0%})\n")

    # 5
    w(f"## 5. 봇 유형별 라운드별 평균 레벨 vs 표준 곡선 (k={k0:g}, 생존자 기준)\n")
    w("| 봇 | " + " | ".join(f"{s}-{r}" for s, r in STD_CURVE) + " |")
    w("|---|" + "---|" * len(STD_CURVE))
    w("| 표준 곡선 | " + " | ".join(f"L{v}" for v in STD_CURVE.values()) + " |")
    for bot in LINE_BOTS:
        w(f"| {BOT_LABEL[bot]} | " + " | ".join(
            f"{np.mean(m0['levels'][(bot, sr)]):.2f}" if m0["levels"][(bot, sr)] else "—" for sr in STD_CURVE) + " |")
    w("")

    # 6
    w(f"## 6. 파워 비율 구간별 강한 쪽 실제 승률 vs 이론값 (k={k0:g}, PvP {len(m0['fights'])}전)\n")
    w("| 파워 비율 | 전투 수 | 실제 승률 | 이론값 (구간 내 평균) |")
    w("|---|---|---|---|")
    fr = np.array(m0["fights"], dtype=float) if m0["fights"] else np.zeros((0, 2))
    for lo, hi in RATIO_BINS:
        sel = (fr[:, 0] >= lo) & (fr[:, 0] < hi)
        if not sel.any():
            w(f"| {lo:g}–{hi:g} | 0 | — | — |")
            continue
        theory = np.mean([win_prob(x, 1.0, k0) for x in fr[sel, 0]])
        w(f"| {lo:g}–{'∞' if hi == float('inf') else f'{hi:g}'} | {int(sel.sum())} | {fr[sel, 1].mean():.3f} | {theory:.3f} |")
    w("")

    # 7
    t = np.array(m0["times"])
    w("## 7. 한 판 평균 실행 시간\n")
    w(f"- 순수 `Lobby` 단일 프로세스: **{plain_ms:.1f} ms/판** ({PLAIN_TIMING_GAMES}판, 계측 없음)")
    w(f"- 참고: 위 실험 중 계측 로비, {args.workers}개 병렬 프로세스별 측정 {t.mean() * 1000:.1f} ms/판 "
      f"(중앙값 {np.median(t) * 1000:.1f} ms; CPU 경합 포함)\n")

    # k 민감도
    w("## k 민감도 (항목 1·4를 k = 2, 3, 4로)\n")
    w("| k | " + " | ".join(BOT_LABEL[b] for b in LINE_BOTS)
      + " | 8등 | 5등 | 4등 | 우승 확정 | 6-2~7-1 종료 |")
    w("|---|" + "---|" * (len(LINE_BOTS) + 5))
    for k, s in ms.items():
        w(f"| {k:g} | " + " | ".join(ci_str(s["by_bot"][b]) for b in LINE_BOTS) + " | "
          + " | ".join(fmt_sr(s["med"][p]) for p in (8, 5, 4, 1)) + f" | {s['in_window']:.0%} |")
    w("| 실제 | " + " | " * len(LINE_BOTS) + "5-1 | 5-5 | 6-1 | 6-5 |  |")
    w("")
    pve_report(w, grouped[("main", k0)], k0)
    return "\n".join(L), gate_ok


PVE_ROUNDS = [(1, 2), (1, 3), (1, 4), (2, 7), (3, 7), (4, 7), (5, 7), (6, 7)]


def pve_report(w, results, k0):
    """항목 8–10: PvE 승률(봇별), 판당 재료 수, 2-1 2성 보유율."""
    win = defaultdict(list)
    for r in results:
        for pid, sr, won, _ in r["pve"]:
            win[(sr, "전체")].append(won)
            win[(sr, r["names"][pid])].append(won)
    cols = ["전체"] + LINE_BOTS
    w(f"## 8. PvE 승률 (k={k0:g}, 그 라운드 생존자 전원; 목표 1-2~1-4 ≥ 90%, x-7 70–85%)\n")
    w("| 라운드 | " + " | ".join(BOT_LABEL.get(c, c) for c in cols) + " |")
    w("|---|" + "---|" * len(cols))
    for sr in PVE_ROUNDS:
        w(f"| {sr[0]}-{sr[1]} | " + " | ".join(f"{np.mean(win[(sr, c)]):.0%}" if win[(sr, c)] else "—" for c in cols)
          + " |")
    w("")
    src = {k: [] for k in ("pve", "carousel", "aug")}
    at47 = []
    for r in results:
        for pid, d in r["comp"].items():
            for k in src:
                src[k].append(d[k])
        at47.extend(r["comp_at_47"].values())
    tot = [a + b + c for a, b, c in zip(src["pve"], src["carousel"], src["aug"])]
    w("## 9. 판당 재료 수 (플레이어-판 평균)\n")
    w(f"- 출처별: PvE {np.mean(src['pve']):.2f} + 회전초밥 {np.mean(src['carousel']):.2f} + 증강 "
      f"{np.mean(src['aug']):.2f} = **{np.mean(tot):.2f}개**")
    w(f"- 4-7 PvE 직후 누적(그때 생존자 {len(at47)}명): **{np.mean(at47):.2f}개** "
      "(PvE를 항상 이기면 약 10.5개 — 감사 1; v1 기본 로비 7.41개)\n")
    ts = [b for r in results for _, b in r["two_star_21"]]
    w("## 10. 2-1 보드에 2성 기물이 있는 비율\n")
    w(f"- {np.mean(ts):.0%} ({len(ts)} 플레이어; v1 감사 2: 리롤 0.4% / 4코 0% / 고밸류 0%)\n")


PLAIN_TIMING_GAMES = 200


def plain_timing(seed: int, win_k: float) -> float:
    """계측 없는 Lobby를 이 프로세스에서 순차 실행한 한 판 평균 시간 (ms)."""
    t0 = time.perf_counter()
    for g in range(PLAIN_TIMING_GAMES):
        Lobby(make_bots(balance_lobby(g)), np.random.default_rng([seed, g]), win_k=win_k).run_to_end()
    return (time.perf_counter() - t0) / PLAIN_TIMING_GAMES * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--win-k", type=float, default=config.WIN_K)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/balance_report.md")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args = ap.parse_args()
    overrides = {}
    for s in args.set:
        name, value = s.split("=", 1)
        if not hasattr(config, name):
            raise SystemExit(f"unknown config name {name}")
        overrides[name] = ast.literal_eval(value)
    for name, value in overrides.items():
        setattr(config, name, value)

    jobs = build_jobs(args, overrides)
    t0 = time.perf_counter()
    grouped = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for key, res in ex.map(run_game, jobs, chunksize=64):
            grouped[tuple(key)].append(res)
    wall = time.perf_counter() - t0
    plain_ms = plain_timing(args.seed, args.win_k)
    text, _ = report(args, overrides, grouped, wall, plain_ms)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
