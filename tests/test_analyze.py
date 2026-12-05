"""scripts/analyze.py: 작은 가짜 run·평가 CSV(evaluate.py 형식)로 그림·표·요약 생성과 CI 계산 확인."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tftrl.stats import mean_ci

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


an = _load("analyze")
ev = _load("evaluate")

SR = [(1, 2), (1, 3), (1, 4)] + [(s, r) for s in (2, 3, 4, 5) for r in (1, 2, 3, 5, 6, 7)]
LINES = ["reroll", "fourcost", "highvalue"]


def _config(algo, seed, reward="ranker", lobby="default", ent=None, eps=None, done=True):
    ac = {"lr": 3e-4 if algo == "ppo" else 1e-4}
    if algo == "ppo":
        ac["ent_coef"] = ent if ent is not None else 0.01
    else:
        ac["eps_decay_frac"] = eps if eps is not None else 0.3
    cfg = {"args": {"algo": algo, "seed": seed, "reward": reward, "lobby": lobby, "total_steps": 40000},
           "algo_config": ac}
    if done:
        cfg["total_wall_sec"] = 1.0
    return cfg


def _games_and_decisions(rng, n, reroll_bias):
    """evaluate.py 열 형식의 가짜 게임·결정 로그. 리롤 도우미(3-2 획득) 판은 획득 후 리롤 라인을 고른다."""
    games, decs = [], []
    for g in range(n):
        helper = rng.random() < 0.4
        lines = [LINES[rng.integers(3)] for _ in SR]
        for i, sr in enumerate(SR):
            if helper and sr >= (3, 2) or rng.random() < reroll_bias:
                lines[i] = "reroll"
        dmg = ["AD" if rng.random() < 0.5 else "AP" for _ in SR]
        placement = int(rng.integers(1, 9))
        for i, (s, r) in enumerate(SR):
            augs = ["목돈:0"] if (s, r) >= (2, 1) else []
            if helper and (s, r) >= (3, 2):
                augs.append("리롤 도우미:1")
            if (s, r) in [(2, 1), (3, 2)]:
                decs.append({"game": g, "stage": s, "round": r, "phase": "AUGMENT", "action": 0,
                             "augments": ";".join(augs[:-1]), "level": 4})
            decs.append({"game": g, "stage": s, "round": r, "phase": "ROUND", "action": int(rng.integers(96)),
                         "level_up": 0, "roll_mode": int(rng.integers(4)), "chosen_line": lines[i],
                         "chosen_dmg": dmg[i], "chosen_loss_mode": int(rng.random() < 0.2), "gold": 10, "hp": 50,
                         "level": min(9, 2 + i // 3), "xp": 0, "streak": 0, "line": 0, "loss_mode": 0,
                         "free_rerolls": 0, "items": "AD_CARRY_ITEM" if rng.random() < 0.3 else "",
                         "components": ";".join(rng.choice(["AD", "AP", "DEF"], size=int(rng.integers(0, 4)))),
                         "augments": ";".join(augs), "board_power": 1.0})
        games.append({"game": g, "seed": 12345 + g, "placement": placement, "reward_ranker": 0.0,
                      "augments": "목돈;리롤 도우미" if helper else "목돈", "aug_tiers": "0-1" if helper else "0",
                      "aug_tier_sum": int(rng.integers(0, 5)), "got_free_reroll_aug": int(rng.random() < 0.3),
                      "aug_econ_sum": float(rng.random() * 40), "aug_combat_sum": float(rng.random() * 30),
                      "final_line": lines[-1], "final_dmg": dmg[-1],
                      "last_pivot_round": "{}-{}".format(*SR[int(rng.integers(len(SR)))]),
                      "n_loss_mode_rounds": int(rng.integers(0, 4)), "early_power_pct": float(rng.random() * 100),
                      "items_ad": int(rng.integers(0, 6)), "items_ap": int(rng.integers(0, 6)),
                      "items_def_based": 0, "final_level": 8, "level_at_4_1": 7})
    return (pd.DataFrame(games, columns=ev.GAME_FIELDS),
            pd.DataFrame(decs).reindex(columns=ev.DECISION_FIELDS))


RUNS = {  # name -> config
    "main_dqn_s0_ranker": _config("dqn", 0),
    "main_dqn_s1_ranker": _config("dqn", 1),
    "main_ppo_s0_ranker": _config("ppo", 0),
    "reward_dqn_s0_symmetric": _config("dqn", 0, reward="symmetric"),
    "hp-min_ppo_s0_ent0.05": _config("ppo", 0, ent=0.05),
    "lobby-gen_dqn_s0_random": _config("dqn", 0, lobby="random"),
    "main_ppo_s1_ranker": _config("ppo", 1, done=False),  # 학습 중 → 제외돼야 함
    "pilot3_ppo": _config("ppo", 0),  # 그룹 접두어 없음 → 제외돼야 함
}


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    root = tmp_path_factory.mktemp("analyze")
    runs, evald = root / "runs", root / "eval"
    evald.mkdir()
    rng = np.random.default_rng(0)
    for k, (name, cfg) in enumerate(RUNS.items()):
        d = runs / name
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        steps = np.arange(1, 5) * 10000
        pd.DataFrame({"step": steps, "mean_placement": 5 - 0.2 * np.arange(4) + rng.random(4) * 0.1,
                      "top4": 0.5, "win": 0.1, "bot2": 0.2}).to_csv(d / "eval_curve.csv", index=False)
        lobbies = ["default", "random"] if name.startswith(("main", "lobby-gen")) else ["default"]
        for lob in lobbies:
            g, dec = _games_and_decisions(rng, 120, 0.1 * k)
            stem = name if lob == "default" else f"{name}__{lob}"
            g.to_csv(evald / f"{stem}.csv", index=False)
            dec.to_csv(evald / f"{stem}_decisions.csv", index=False)
    # 경합 기록 (scripts/eval_contention.py 형식): main_dqn_s0만 → 해당 run만 병합돼야 함
    main0 = pd.read_csv(evald / "main_dqn_s0_ranker.csv")
    cont = {"game": main0.game, "seed": main0.seed, "placement": main0.placement}
    for cp in ("32", "41", "51"):
        cont[f"others_line_{cp}"] = [";".join(map(str, rng.integers(0, 3, 6))) for _ in range(len(main0))]
        cont[f"chosen_line_{cp}"] = rng.integers(0, 6, len(main0))
    pd.DataFrame(cont).to_csv(evald / "main_dqn_s0_ranker__contention.csv", index=False)
    # 증강 제시 기록 (scripts/eval_augments.py 형식): main_dqn_s0만
    names = ["목돈", "리롤 도우미", "상징", "강화"]
    aug = {"game": main0.game, "seed": main0.seed, "placement": main0.placement}
    for k in ("21", "32", "42"):
        offers = [rng.choice(names, 3, replace=False) for _ in range(len(main0))]
        aug[f"offers_{k}"] = [";".join(o) for o in offers]
        aug[f"tier_{k}"] = 1
        aug[f"chosen_{k}"] = [o[0] for o in offers]
    pd.DataFrame(aug).to_csv(evald / "main_dqn_s0_ranker__augments.csv", index=False)
    for b in ["reroll", "fasthv", "random"]:
        g, dec = _games_and_decisions(rng, 120, 0.5)
        g.to_csv(evald / f"bot_{b}.csv", index=False)
        dec.to_csv(evald / f"bot_{b}_decisions.csv", index=False)
    out, summary = root / "fig", root / "summary.md"
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze.py"), "--runs", str(runs), "--eval",
                          str(evald), "--out", str(out), "--summary", str(summary)],
                         capture_output=True, text=True, encoding="utf-8", cwd=ROOT,
                         env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    assert res.returncode == 0, res.stderr[-3000:]
    return {"runs": runs, "eval": evald, "out": out, "summary": summary, "stdout": res.stdout}


def test_outputs_created(fake):
    expected = ["fig_learning_curves.png", "fig_main_bars.png", "tab_main.md", "fig_reward_ablation.png",
                "fig_hparams.png", "tab_lobby_variants.md", "fig_line_by_augment.png", "fig_tier_pattern.png",
                "fig_free_reroll_line.png", "fig_dmg_by_items.png", "fig_commit_round.png",
                "fig_lossstreak_by_early_power.png", "fig_level_timeline.png", "fig_decision_time_conditioning.png",
                "tab_decision_time.md", "tab_env_iterations.md", "fig_ppo_entropy.png", "tab_ppo_entropy.md",
                "fig_contention.png", "tab_contention.md", "tab_contention_all.md", "tab_decision_time_seeds.md",
                "tab_ppo_runs.md", "fig_augment_choice.png", "tab_augment_choice.md", "tab_augment_by_line.md",
                "tab_loss_streak.md", "tab_stat_tests.md", "tab_contention_material.md"]
    for name in expected:
        p = fake["out"] / name
        assert p.exists() and p.stat().st_size > 0, name
    text = fake["summary"].read_text(encoding="utf-8")
    for head in ["## 메인 결과", "## 보상 비교", "## 추가 1. 결정 시점", "## 추가 2. 환경 반복", "## 추가 3. PPO 엔트로피",
                 "## 판정 초안", "## 추가 7. 통계 검정"]:
        assert head in text, head


def test_run_selection_uses_config(fake):
    A = an.Analyzer(fake["runs"], fake["eval"], fake["out"], fake["summary"])
    assert "main_ppo_s1_ranker" not in set(A.runs.run)  # 학습 미완료
    assert "pilot3_ppo" not in set(A.runs.run)  # 그룹 접두어 없음
    assert set(A.select("dqn").run) == {"main_dqn_s0_ranker", "main_dqn_s1_ranker"}
    assert set(A.select("ppo", vary="ent_coef").run) == {"main_ppo_s0_ranker", "hp-min_ppo_s0_ent0.05"}
    assert set(A.select("dqn", lobby="random").run) == {"lobby-gen_dqn_s0_random"}


def test_main_table_ci_is_seed_mean(fake):
    """DQN(시드 2개)의 평균 등수 = 시드별 평균의 mean_ci, PPO(시드 1개)는 판 단위 CI."""
    per_seed = [pd.read_csv(fake["eval"] / f"main_dqn_s{s}_ranker.csv").placement.mean() for s in (0, 1)]
    m, h = mean_ci(per_seed)
    ppo = pd.read_csv(fake["eval"] / "main_ppo_s0_ranker.csv").placement
    pm, ph = mean_ci(ppo)
    tab = (fake["out"] / "tab_main.md").read_text(encoding="utf-8")
    assert f"| DQN | 2 run / 240판 | {m:.3f} ± {h:.3f} |" in tab
    assert f"| PPO | 1 run / 120판 | {pm:.3f} ± {ph:.3f} |" in tab


def test_stat_tests_paired_vs_bot(fake):
    """짝지은 비교: run별 (정책 − 봇) 판별 차이 평균 → 시드 간 t. 표의 DQN − 빠른고밸류봇 행이 직접 계산과 같다."""
    bot = pd.read_csv(fake["eval"] / "bot_fasthv.csv").set_index("game").placement
    per = [(pd.read_csv(fake["eval"] / f"main_dqn_s{s}_ranker.csv").set_index("game").placement - bot).mean()
           for s in (0, 1)]
    m, h = mean_ci(per)
    tab = (fake["out"] / "tab_stat_tests.md").read_text(encoding="utf-8")
    assert f"| DQN − 빠른고밸류봇 | 평균 등수 | 같은 판 짝지은 차이, 시드 간 t | 시드 2 × 120판 | {m:+.3f} ± {h:.3f}등 |" in tab
    assert "Holm" in tab


def test_ci_table_units():
    df = pd.DataFrame({"run": ["a"] * 4 + ["b"] * 4, "game": [0, 0, 1, 1] * 2,
                       "k": [0] * 8, "v": [1.0, 3.0, 5.0, 5.0, 2.0, 2.0, 4.0, 6.0]})
    seed = an.ci_table(df, "k", "v", "seed").loc[0]
    assert (seed["mean"], seed["half"]) == pytest.approx(mean_ci([3.5, 3.5]))
    game = an.ci_table(df, "k", "v", "game").loc[0]  # 판별 평균 2, 5, 2, 5
    assert (game["mean"], game["half"]) == pytest.approx(mean_ci([2.0, 5.0, 2.0, 5.0]))
    assert game["n_games"] == 4


def test_event_study_did():
    """획득 직후부터만 리롤로 바꾸는 판 → 획득 전 초과분 0, 이중차분 1 (미획득 판은 리롤 안 함)."""
    rows = []
    for g in range(50):
        acq = g < 25
        for pos in range(8):
            rows.append({"run": "r", "game": g, "stage": 2 + pos // 4, "round": pos % 4 + 1, "pos": pos,
                         "has_helper": acq and pos >= 4, "is_reroll": float(acq and pos >= 4)})
    a = an.event_study(pd.DataFrame(rows), "has_helper")
    s = an.event_summary(a, "game")
    assert s["n_games"] == 25
    assert s["before"]["excess"]["mean"] == pytest.approx(0.0)
    assert s["jump"]["mean"] == pytest.approx(1.0)
    assert "증강을 보고 라인을 바꾼" in an.judge_event(s)
    assert "역인과 아님" not in an.judge_event(s)


def test_compare_wording():
    """CI 겹침이 아니라 Welch t: 겹치지만 p < 0.05인 경우도 차이로 판정하고, p ≥ 0.05는 '검출되지 않음'."""
    def row(vals):
        m, h = mean_ci(vals)
        return pd.Series({"mean": m, "half": h, "n_units": len(vals), "n_games": 1000 * len(vals),
                          "sd": float(np.std(vals, ddof=1))})
    a, b = row([0.5, 0.52, 0.48, 0.51, 0.49]), row([0.45, 0.55, 0.40, 0.60, 0.50])
    c = row([0.10, 0.12, 0.08, 0.11, 0.09])
    assert "검출되지 않는다" in an.compare(a, b, "A", "B", pct=True)
    assert "A 쪽이 더 높다" in an.compare(a, c, "A", "C", pct=True)
    assert "시드 단위" in an.compare(a, c, "A", "C", pct=True)
    # CI는 겹치지만 Welch p < 0.05 (DQN lr 1e-4 vs 3e-4와 같은 모양)
    d, e = row([3.42, 3.29, 3.74, 3.71, 3.60]), row([4.05, 3.90, 4.14])
    assert abs(d["mean"] - e["mean"]) <= d["half"] + e["half"]
    assert "기본 쪽이 더 높다" not in an.compare(d, e, "기본", "3e-4") and "3e-4 쪽이 더 높다" in an.compare(d, e, "기본", "3e-4")


def test_loss_cols_counts_pvp_only(tmp_path):
    """연패 운영: PvE 라운드(스테이지 1, x-7) 선택은 PvP 지표에서 빠지고 참고 열(n_loss_mode_rounds)에는 남는다."""
    dec = pd.DataFrame({"game": [0] * 5 + [1] * 2, "stage": [1, 2, 2, 3, 3, 2, 2], "round": [2, 1, 7, 2, 7, 1, 2],
                        "phase": "ROUND", "chosen_loss_mode": [1, 1, 1, 0, 1, 0, 0]})
    dec.to_csv(tmp_path / "r_decisions.csv", index=False)
    games = pd.DataFrame({"run": "r", "game": [0, 1], "placement": [3, 4], "n_loss_mode_rounds": [4, 0],
                          "final_line": "reroll", "final_dmg": "AD"})
    A = an.Analyzer.__new__(an.Analyzer)
    A.eval_dir, A._csv, A.logs = tmp_path, {}, []
    e = an.Ent("dqn", "DQN", "#000", ["r"], games)
    g = an.loss_cols(A, e).set_index("game")
    assert g.n_loss_pvp.tolist() == [1.0, 0.0] and g.n_loss_pve.tolist() == [3.0, 0.0]
    assert g.used_loss_pvp.tolist() == [1.0, 0.0] and g.used_loss.tolist() == [1.0, 0.0]


def test_contention_merged(fake):
    """<run>__contention.csv가 있는 run만 병합 → DQN 5-1 행 = main_dqn_s0의 판 수."""
    tab = (fake["out"] / "tab_contention.md").read_text(encoding="utf-8")
    assert "| DQN | 3-2 | 120 |" in tab and "| DQN | 5-1 | 120 |" in tab
    assert "| PPO |" not in tab


def test_contention_frame_values(tmp_path):
    """고른 라인 경합·다른 5개 라인 평균·덜 붐비는 캐리 유형(라인 index ^ 1과 비교, 동률 NaN)."""
    pd.DataFrame({"game": [0, 1], "seed": [1, 2], "placement": [3, 4], "others_line_51": ["0;2;1;1;1;2", "1;1;0;0;3;2"],
                  "chosen_line_51": [0, 4]}).to_csv(tmp_path / "r__contention.csv", index=False)
    A = an.Analyzer.__new__(an.Analyzer)
    A.eval_dir, A._csv, A.logs = tmp_path, {}, []
    e = an.Ent("dqn", "DQN", "#000", ["r"], pd.DataFrame({"run": ["r", "r"], "game": [0, 1], "placement": [3, 4]}))
    f = an.contention_frame(A, e)
    assert f.chosen.tolist() == [0, 3]
    assert f.others.tolist() == pytest.approx([7 / 5, 4 / 5])
    assert f.less.tolist() == [1.0, 0.0]  # 0 vs 2 → 덜 붐빔, 3 vs 2 → 더 붐빔
    assert A.logs == []


def test_augment_pick_rate(fake):
    """가짜 기록은 항상 첫 제시를 고름 → 증강별 선택률 = 그 증강이 첫 칸에 제시된 비율."""
    a = pd.read_csv(fake["eval"] / "main_dqn_s0_ranker__augments.csv")
    offers = pd.concat([a[f"offers_{k}"].str.split(";") for k in ("21", "32", "42")])
    first = offers.map(lambda o: o[0] == "상징").sum() / offers.map(lambda o: "상징" in o).sum()
    tab = (fake["out"] / "tab_augment_choice.md").read_text(encoding="utf-8")
    assert f"| 상징 | {100 * first:.1f}% (표본 1)" in tab


def test_pct_yerr_clips_to_range():
    y = an.pct_yerr(np.array([10.0, 95.0]), np.array([30.0, 30.0]), True)
    assert y[0].tolist() == [10.0, 30.0] and y[1].tolist() == [30.0, 5.0]
    assert an.pct_yerr(np.array([3.0]), np.array([5.0]), False).tolist() == [5.0]


def test_mat_pair_diff_is_within_seed():
    rows = []
    for run, (ap_hi, ad_hi) in {"a": (0.9, 0.5), "b": (0.4, 0.0)}.items():
        for i in range(20):
            rows.append({"run": run, "mat_bin": an.MAT_BINS[4], "is_ap": float(i < 20 * ap_hi)})
            rows.append({"run": run, "mat_bin": an.MAT_BINS[0], "is_ap": float(i < 20 * ad_hi)})
    d = an.mat_pair_diff(pd.DataFrame(rows)).set_index("run")["diff"]
    assert d.to_dict() == pytest.approx({"a": 0.4, "b": 0.4})


def test_contention_path_reads_lobby_from_name(tmp_path):
    A = an.Analyzer.__new__(an.Analyzer)
    A.eval_dir = tmp_path
    assert an.contention_path(A, "r", False).name == "r__contention.csv"
    assert an.contention_path(A, "r", False, "random").name == "r__random__contention.csv"
    assert an.contention_path(A, "fasthv", True, "random").name == "bot_fasthv__random__contention.csv"


def test_within_kind_slope_and_boot():
    """종류 0을 경합 n에 따라 1 − 0.1n 확률로 고르는 정책 → 종류 고정효과 기울기 음수, 부트스트랩 구간이 0을 제외."""
    rng = np.random.default_rng(1)
    rows = []
    for g in range(600):
        n = rng.integers(0, 6, 3)
        kind = 0 if rng.random() < 1 - 0.1 * n[0] else 1
        for k in range(3):
            rows.append({"run": "r", "game": g, "k": k, "n": int(n[k]), "picked": float(kind == k)})
    d = pd.DataFrame(rows)
    b = an.within_kind_slope(d)
    lo, hi = an.slope_boot_ci(d)
    assert b < 0 and lo < b < hi < 0
    const = d.assign(picked=(d.k == 0).astype(float))  # 고정 라인 → 기울기 0
    assert an.within_kind_slope(const) == pytest.approx(0.0)
