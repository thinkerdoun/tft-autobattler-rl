# v2.1 연패·반등 분석

- 연패 = 스테이지 2–4 라운드 결정 시점 연속 기록 ≤ −3, 반등 = 게임 전체에서 연속 기록이 가장 낮았던 라운드 결정 이후 연승 ≥ 3에 도달. v2.1 기본 로비 1000판 × (DQN 5시드, PPO 5시드, 봇 4종)에서 집계했다(`scripts/streak_analysis.py`).
- DQN은 3연패 이상 판의 60%에서 이후 3연승으로 반등한다(반등 판 평균 3.58등, 4등 안 71%). 반등하지 않은 연패 판은 평균 5.99등이다.
- 일부러 고른 연패 운영은 이득이 없다: 사용한 판 3.97등 vs 미사용 3.89등(PPO는 사용 0%). 반사실 근거: `docs/review/v2_audit_rules.md` 2번 항목, DQN s2 3000판에서 PvP 연패 비트만 제거하면 3.709 → 3.672, **−0.037 ± 0.010등**(제거하면 좋아짐 = 이 행동은 손해).

## 실행 결과

```
v2.1, default lobby, 1000 games per run; loss streak = streak <= -3 at some ROUND decision in stages 2-4

group               games  LS>=3 %  place(LS)  top4(LS)  comeback%  place(noLS)  intent-loss games %
DQN (5 seeds)        5000     53.5       4.54     50.2%      60.0%         3.18                24.1%
PPO (5 seeds)        5000     56.9       4.65     46.6%      62.7%         3.39                 0.0%
bot fasthv           1000     68.9       4.83     41.7%      50.7%         3.32                 0.0%
bot fourcost         1000     72.8       4.91     44.4%      59.3%         3.15                 0.0%
bot reroll           1000     61.5       4.99     36.4%      55.1%         3.48                 0.0%
bot adaptive_rv2     1000     69.6       4.84     43.1%      62.2%         3.10                 0.0%

DQN intentional loss-mode (PvP) games: 1203 (24.1%), mean place 3.97 vs 3.89 without; top4 64.7% vs 64.5%
DQN loss-streak games with comeback (later win streak>=3): 1603 mean place 3.58, top4 71.1%; without comeback: 1070 mean place 5.99
```
