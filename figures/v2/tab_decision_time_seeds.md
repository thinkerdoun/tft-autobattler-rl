# 결정 시점 조건부 분석: 시드별 값

증강 행: 획득 판 수, 획득 후 3결정 리롤 라인 비율, 획득 전 초과분, 이중차분 (모두 그 run의 판 단위 95% CI). 재료 행: 그 구간에서 AP≥2×AD일 때와 AD≥2×AP일 때의 AP 캐리 선택 비율과 차이(결정 20개 이상인 구간만).

| 정책 | 항목 | run | 획득 판 | 획득 후 리롤 / AP 우세 | 획득 전 초과분 / AD 우세 | 이중차분 / 차이 |
|---|---|---|---|---|---|---|
| DQN | 리롤 도우미 | v2_main_dqn_s0_ranker | 5 | 46.7% ± 62.8%p | 14.5% ± 22.5%p | -8.0% ± 74.1%p |
| DQN | 리롤 도우미 | v2_main_dqn_s1_ranker | 234 | 77.4% ± 3.8%p | -3.3% ± 3.7%p | 16.7% ± 4.9%p |
| DQN | 리롤 도우미 | v2_main_dqn_s2_ranker | 9 | 51.9% ± 31.7%p | 0.0% ± 19.0%p | 30.5% ± 28.9%p |
| DQN | 리롤 도우미 | v2_main_dqn_s3_ranker | 228 | 47.4% ± 4.4%p | -2.3% ± 2.5%p | 27.8% ± 4.6%p |
| DQN | 리롤 도우미 | v2_main_dqn_s4_ranker | 46 | 58.7% ± 12.4%p | 0.4% ± 8.1%p | 24.1% ± 11.5%p |
| DQN | 리롤 뭉치 | v2_main_dqn_s0_ranker | 192 | 23.3% ± 4.6%p | 1.5% ± 3.3%p | 2.2% ± 4.5%p |
| DQN | 리롤 뭉치 | v2_main_dqn_s1_ranker | 21 | 63.5% ± 15.1%p | 10.9% ± 12.1%p | 7.5% ± 13.2%p |
| DQN | 리롤 뭉치 | v2_main_dqn_s2_ranker | 197 | 27.1% ± 5.1%p | -0.3% ± 3.4%p | 2.0% ± 4.6%p |
| DQN | 리롤 뭉치 | v2_main_dqn_s3_ranker | 227 | 26.4% ± 4.0%p | 0.6% ± 3.5%p | 4.9% ± 4.3%p |
| DQN | 리롤 뭉치 | v2_main_dqn_s4_ranker | 8 | 16.7% ± 14.9%p | -0.6% ± 24.9%p | 2.0% ± 30.6%p |
| DQN | 재료: 2-1 이후 전체 결정 | v2_main_dqn_s0_ranker | — | AP우세 44% | AD우세 25% | 차이 +19%p |
| DQN | 재료: 2-1 이후 전체 결정 | v2_main_dqn_s1_ranker | — | AP우세 71% | AD우세 28% | 차이 +43%p |
| DQN | 재료: 2-1 이후 전체 결정 | v2_main_dqn_s2_ranker | — | AP우세 67% | AD우세 28% | 차이 +40%p |
| DQN | 재료: 2-1 이후 전체 결정 | v2_main_dqn_s3_ranker | — | AP우세 50% | AD우세 24% | 차이 +26%p |
| DQN | 재료: 2-1 이후 전체 결정 | v2_main_dqn_s4_ranker | — | AP우세 69% | AD우세 43% | 차이 +26%p |
| DQN | 재료: 첫 회전초밥 전(2-1~2-3) | v2_main_dqn_s0_ranker | — | AP우세 45% | AD우세 23% | 차이 +22%p |
| DQN | 재료: 첫 회전초밥 전(2-1~2-3) | v2_main_dqn_s1_ranker | — | AP우세 80% | AD우세 13% | 차이 +66%p |
| DQN | 재료: 첫 회전초밥 전(2-1~2-3) | v2_main_dqn_s2_ranker | — | AP우세 88% | AD우세 35% | 차이 +53%p |
| DQN | 재료: 첫 회전초밥 전(2-1~2-3) | v2_main_dqn_s3_ranker | — | AP우세 56% | AD우세 12% | 차이 +44%p |
| DQN | 재료: 첫 회전초밥 전(2-1~2-3) | v2_main_dqn_s4_ranker | — | AP우세 58% | AD우세 34% | 차이 +23%p |
| PPO | 리롤 도우미 | v2_main_ppo_s0_ranker | 13 | 5.1% ± 7.6%p | 6.4% ± 16.8%p | -25.7% ± 14.9%p |
| PPO | 리롤 도우미 | v2_main_ppo_s1_ranker | 5 | 40.0% ± 34.6%p | 5.4% ± 44.1%p | 4.5% ± 37.6%p |
| PPO | 리롤 도우미 | v2_main_ppo_s2_ranker | 4 | 0.0% ± 0.0%p | 8.1% ± 28.3%p | -11.3% ± 38.3%p |
| PPO | 리롤 도우미 | v2_main_ppo_s3_ranker | 2 | 0.0% ± 0.0%p | 5.9% ± 211.8%p | -9.7% ± 211.8%p |
| PPO | 리롤 도우미 | v2_main_ppo_s4_ranker | 503 | 87.9% ± 2.0%p | 0.1% ± 1.6%p | 15.0% ± 1.8%p |
| PPO | 리롤 뭉치 | v2_main_ppo_s0_ranker | 156 | 34.0% ± 5.7%p | -1.3% ± 4.7%p | 12.6% ± 6.5%p |
| PPO | 리롤 뭉치 | v2_main_ppo_s1_ranker | 100 | 50.0% ± 7.6%p | 1.0% ± 4.4%p | 12.3% ± 6.3%p |
| PPO | 리롤 뭉치 | v2_main_ppo_s2_ranker | 121 | 30.6% ± 7.6%p | 0.7% ± 3.2%p | 7.2% ± 3.7%p |
| PPO | 리롤 뭉치 | v2_main_ppo_s3_ranker | 119 | 23.8% ± 6.3%p | 0.9% ± 3.4%p | -3.1% ± 3.9%p |
| PPO | 리롤 뭉치 | v2_main_ppo_s4_ranker | 128 | 79.2% ± 4.8%p | 0.9% ± 3.7%p | 7.4% ± 3.4%p |
| PPO | 재료: 2-1 이후 전체 결정 | v2_main_ppo_s0_ranker | — | AP우세 84% | AD우세 27% | 차이 +57%p |
| PPO | 재료: 2-1 이후 전체 결정 | v2_main_ppo_s1_ranker | — | AP우세 9% | AD우세 16% | 차이 -7%p |
| PPO | 재료: 2-1 이후 전체 결정 | v2_main_ppo_s2_ranker | — | AP우세 61% | AD우세 20% | 차이 +40%p |
| PPO | 재료: 2-1 이후 전체 결정 | v2_main_ppo_s3_ranker | — | AP우세 30% | AD우세 24% | 차이 +6%p |
| PPO | 재료: 2-1 이후 전체 결정 | v2_main_ppo_s4_ranker | — | AP우세 18% | AD우세 25% | 차이 -7%p |
| PPO | 재료: 첫 회전초밥 전(2-1~2-3) | v2_main_ppo_s0_ranker | — | AP우세 91% | AD우세 50% | 차이 +41%p |
| PPO | 재료: 첫 회전초밥 전(2-1~2-3) | v2_main_ppo_s1_ranker | — | AP우세 0% | AD우세 0% | 차이 +0%p |
| PPO | 재료: 첫 회전초밥 전(2-1~2-3) | v2_main_ppo_s2_ranker | — | AP우세 66% | AD우세 11% | 차이 +55%p |
| PPO | 재료: 첫 회전초밥 전(2-1~2-3) | v2_main_ppo_s3_ranker | — | AP우세 43% | AD우세 34% | 차이 +10%p |
| PPO | 재료: 첫 회전초밥 전(2-1~2-3) | v2_main_ppo_s4_ranker | — | AP우세 1% | AD우세 1% | 차이 +1%p |
