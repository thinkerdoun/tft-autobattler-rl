"""Loss streaks and comebacks in v2.1 eval logs (1000 games per run).
v2.1 결정 로그에서 연패·반등 집계, 실행: uv run python scripts/streak_analysis.py
"""
import glob
import numpy as np
import pandas as pd

ROOT = "results/v21/eval"
groups = {
    "DQN (5 seeds)": sorted(glob.glob(f"{ROOT}/v21_main_dqn_s*_ranker_decisions.csv")),
    "PPO (5 seeds)": sorted(glob.glob(f"{ROOT}/v21_main_ppo_s*_ranker_decisions.csv")),
    "bot fasthv": [f"{ROOT}/bot_fasthv_decisions.csv"],
    "bot fourcost": [f"{ROOT}/bot_fourcost_decisions.csv"],
    "bot reroll": [f"{ROOT}/bot_reroll_decisions.csv"],
    "bot adaptive_rv2": [f"{ROOT}/bot_adaptive_rv2_decisions.csv"],
}

rows = []
for name, files in groups.items():
    per = []
    for f in files:
        d = pd.read_csv(f)
        g = pd.read_csv(f.replace("_decisions.csv", ".csv"))
        place = g.set_index(g.columns[0])["placement"] if "game" not in g.columns else g.set_index("game")["placement"]
        r = d[d["phase"] == "ROUND"].copy()
        mid = r[(r["stage"] >= 2) & (r["stage"] <= 4)]
        for game, gr in mid.groupby("game"):
            gr = gr.sort_values(["stage", "round"])
            st = gr["streak"].to_numpy()
            min_st = st.min()
            # comeback: after reaching the min streak (<=-3), a win streak >= +3 later in the game
            all_r = r[r["game"] == game].sort_values(["stage", "round"])
            idx_min = np.argmin(all_r["streak"].to_numpy())
            later_max = all_r["streak"].to_numpy()[idx_min:].max()
            chose = int(((all_r["chosen_loss_mode"] == True) & ~all_r["round"].eq(7) & all_r["stage"].ge(2)).sum())
            per.append(dict(group=name, file=f, game=game, min_streak=min_st, later_max=later_max,
                            chose_loss_pvp=chose, placement=int(place.get(game, np.nan))))
    df = pd.DataFrame(per)
    rows.append(df)

all_df = pd.concat(rows)
print("v2.1, default lobby, 1000 games per run; loss streak = streak <= -3 at some ROUND decision in stages 2-4\n")
print(f"{'group':18} {'games':>6} {'LS>=3 %':>8} {'place(LS)':>10} {'top4(LS)':>9} {'comeback%':>10} {'place(noLS)':>12} {'intent-loss games %':>20}")
for name, df in all_df.groupby("group", sort=False):
    ls = df[df["min_streak"] <= -3]
    nls = df[df["min_streak"] > -3]
    cb = (ls["later_max"] >= 3).mean() * 100 if len(ls) else np.nan
    print(f"{name:18} {len(df):6d} {100*len(ls)/len(df):8.1f} {ls['placement'].mean():10.2f} {100*(ls['placement']<=4).mean():8.1f}% "
          f"{cb:9.1f}% {nls['placement'].mean():12.2f} {100*(df['chose_loss_pvp']>0).mean():19.1f}%")

# DQN: games with intentional PvP loss mode vs not
dq = all_df[all_df["group"] == "DQN (5 seeds)"]
used = dq[dq["chose_loss_pvp"] > 0]; notu = dq[dq["chose_loss_pvp"] == 0]
print(f"\nDQN intentional loss-mode (PvP) games: {len(used)} ({100*len(used)/len(dq):.1f}%), mean place {used['placement'].mean():.2f} "
      f"vs {notu['placement'].mean():.2f} without; top4 {100*(used['placement']<=4).mean():.1f}% vs {100*(notu['placement']<=4).mean():.1f}%")
# comeback detail for DQN: loss streak games split by comeback
ls = dq[dq["min_streak"] <= -3]
cbk = ls[ls["later_max"] >= 3]; nocb = ls[ls["later_max"] < 3]
print(f"DQN loss-streak games with comeback (later win streak>=3): {len(cbk)} mean place {cbk['placement'].mean():.2f}, "
      f"top4 {100*(cbk['placement']<=4).mean():.1f}%; without comeback: {len(nocb)} mean place {nocb['placement'].mean():.2f}")
