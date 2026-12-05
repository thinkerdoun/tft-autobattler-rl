# run별 라인 고정 여부

최다 라인 = 1000판 중 가장 많이 끝난 라인(종류-캐리 유형). 5% 이상 라인 수 = 판의 5% 이상에서 최종 라인이었던 라인 수.

| 설정 | run | 최다 라인 | 비율 | 5% 이상 라인 수 | 라운드 행동 수 | PvP 연패 사용 판 | 평균 등수 |
|---|---|---|---|---|---|---|---|
| PPO ent 0.01 (기본) | main_ppo_s0_ranker | reroll-AP | 100.0% | 1 | 4 | 0% | 4.126 |
| PPO ent 0.01 (기본) | main_ppo_s1_ranker | fourcost-AP | 99.8% | 1 | 8 | 0% | 3.283 |
| PPO ent 0.01 (기본) | main_ppo_s2_ranker | reroll-AP | 100.0% | 1 | 5 | 0% | 3.997 |
| PPO ent 0.01 (기본) | main_ppo_s3_ranker | reroll-AD | 100.0% | 1 | 7 | 0% | 4.665 |
| PPO ent 0.01 (기본) | main_ppo_s4_ranker | fourcost-AD | 100.0% | 1 | 12 | 0% | 3.739 |
| PPO ent 0.03 | hp-min_ppo_s0_ent0.03 | reroll-AD | 100.0% | 1 | 9 | 0% | 4.665 |
| PPO ent 0.03 | hp-min_ppo_s1_ent0.03 | reroll-AD | 100.0% | 1 | 14 | 0% | 4.580 |
| PPO ent 0.03 | hp-min_ppo_s2_ent0.03 | fourcost-AD | 100.0% | 1 | 18 | 0% | 3.296 |
| PPO ent 0.05 | hp-min_ppo_s0_ent0.05 | reroll-AP | 98.0% | 1 | 15 | 0% | 4.193 |
| PPO ent 0.05 | hp-min_ppo_s1_ent0.05 | fourcost-AP | 100.0% | 1 | 17 | 0% | 3.791 |
| PPO ent 0.05 | hp-min_ppo_s2_ent0.05 | fourcost-AP | 100.0% | 1 | 19 | 0% | 3.839 |
| PPO lr 0.0001 | hp-extra_ppo_s0_lr1e-4 | fourcost-AP | 99.9% | 1 | 6 | 0% | 5.389 |
| PPO lr 0.0001 | hp-extra_ppo_s1_lr1e-4 | reroll-AP | 100.0% | 1 | 4 | 0% | 4.240 |
| PPO lr 0.0001 | hp-extra_ppo_s2_lr1e-4 | reroll-AP | 100.0% | 1 | 3 | 0% | 4.055 |
| PPO lr 0.001 | hp-extra_ppo_s0_lr1e-3 | fourcost-AP | 100.0% | 1 | 21 | 0% | 3.795 |
| PPO lr 0.001 | hp-extra_ppo_s1_lr1e-3 | reroll-AP | 96.9% | 1 | 17 | 0% | 4.313 |
| PPO lr 0.001 | hp-extra_ppo_s2_lr1e-3 | fourcost-AD | 99.9% | 1 | 29 | 14% | 3.445 |
| PPO-MF (출력 분리) | ppo-mf_ppo_mf_s0_ranker | reroll-AD | 100.0% | 1 | 10 | 0% | 4.301 |
| PPO-MF (출력 분리) | ppo-mf_ppo_mf_s1_ranker | reroll-AP | 100.0% | 1 | 8 | 0% | 3.652 |
| PPO-MF (출력 분리) | ppo-mf_ppo_mf_s2_ranker | reroll-AD | 100.0% | 1 | 8 | 0% | 4.505 |
| PPO-MF (출력 분리) | ppo-mf_ppo_mf_s3_ranker | reroll-AD | 100.0% | 1 | 10 | 0% | 4.495 |
| PPO-MF (출력 분리) | ppo-mf_ppo_mf_s4_ranker | reroll-AP | 100.0% | 1 | 8 | 0% | 3.566 |
| DQN 기본 (참고) | main_dqn_s0_ranker | fourcost-AP | 40.3% | 5 | 89 | 27% | 3.419 |
| DQN 기본 (참고) | main_dqn_s1_ranker | fourcost-AD | 45.5% | 4 | 89 | 21% | 3.289 |
| DQN 기본 (참고) | main_dqn_s2_ranker | reroll-AP | 35.9% | 6 | 91 | 31% | 3.739 |
| DQN 기본 (참고) | main_dqn_s3_ranker | reroll-AP | 62.9% | 5 | 85 | 32% | 3.711 |
| DQN 기본 (참고) | main_dqn_s4_ranker | reroll-AP | 38.4% | 6 | 89 | 38% | 3.596 |
