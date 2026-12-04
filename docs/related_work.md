# 관련 연구 및 시뮬레이터 수치 근거

- 작성일: 2026-12-04 (Task 13)
- 이 문서의 범위: (a) 사용한 RL 알고리즘의 원 논문 요약과 본 프로젝트 적용점, (b) TFT·오토배틀러 AI 선행 사례, (c) 시뮬레이터 수치 근거 표, (d) 추상화 비율 표와 가정 목록, 마지막에 보고서 PPT용 참고문헌.
- **수치 기준 세트**: 주로 **Set 19 "Prismatic Tour" (패치 19.1, Riot 공지 2026-12-01)**. Set 19는 출시 3일째라 상세 자료는 대부분 **Set 18 "Enchanted Wilds" (패치 18.1~18.7)** 기준이고, 표마다 어느 세트인지 적었다.
- **출처 취급**: (a)는 이 문서 작성 시 논문 서지를 직접 확인했다(arXiv 메타데이터, Crossref). (b)~(d)는 `docs/research/r1~r4`(2026-12-04, 조사 워커 R1~R4)의 결과를 재조사 없이 요약·인용한 것이고, 원 출처 URL은 그대로 유지했다. 원 조사에서 "미확인"인 것은 여기서도 "미확인"으로 둔다. 본 문서에서 새로 계산한 값은 "(파생)"으로 표시했다.
- 참고문헌 번호 `[N]`은 문서 끝 "참고문헌"과 대응한다.

---

## 1. 알고리즘 근거 (DQN, Double DQN, PPO, 무효 행동 마스킹)

### 1.1 DQN — Mnih et al. (2015) [1]

**핵심 아이디어**
- Q-learning의 행동가치 함수 Q(s,a)를 심층 신경망으로 근사한다. 순진하게 결합하면 불안정한 이유(연속 샘플의 상관, 타깃이 매 업데이트마다 바뀜)를 두 장치로 해결한다.
  - **경험 재생(experience replay)**: 전이 (s,a,r,s')를 버퍼에 쌓고 무작위 미니배치로 학습해 샘플 간 상관을 줄인다.
  - **타깃 네트워크**: TD 타깃 `y = r + γ max_a' Q_target(s',a')`을 계산하는 파라미터를 일정 주기로만 복사해 고정한다.
- 탐험은 ε-greedy(ε를 점차 감소). 논문은 이를 Atari 2600 49개 게임에 같은 구조·하이퍼파라미터로 적용해 다수 게임에서 인간 수준 이상을 보고했다(Nature 518, 529–533).

**본 프로젝트에서의 사용** (spec §9, plan Task 8)
- 이산 행동 96개의 단일 헤드 MLP(은닉 256×2)로 Q를 근사하고, 리플레이 버퍼(20만), 타깃 네트워크(2,000 업데이트마다 복사), ε-greedy(1.0→0.05, 전체 스텝의 30% 동안 선형 감소)를 쓴다. 이 하이퍼파라미터는 논문의 값을 그대로 옮긴 것이 아니라 소규모 환경에 맞춘 우리 설정이다.
- **행동 마스크**: phase마다 유효한 행동이 다르므로 탐험(무작위 행동)과 greedy 선택(argmax) 모두 유효 행동 집합 안에서만 한다. 마스크는 다음 상태 `next_mask`도 리플레이에 같이 저장한다(타깃 계산에 필요). 마스크를 DQN의 argmax에 적용하는 방식 자체는 [4]가 다룬 정책경사 마스킹과는 다른 확장이며, 이 문서는 그 부분에 대한 이론 보장을 주장하지 않는다.
- **종료 시 순위 보상**: 중간 보상 없이 에피소드 끝(에이전트 탈락 시점)에서만 순위 보상(spec §7.3 표)을 준다. 따라서 TD 타깃은 거의 모든 전이에서 `r=0`이고 가치가 γ를 따라 역전파되는 구조다.
- **γ=0.995**: 한 판이 약 50스텝이고 보상이 끝에만 있으므로, γ가 작으면 초반 결정에 보상 신호가 거의 도달하지 못한다. 50스텝 뒤 보상의 할인 계수는 γ=0.995에서 0.995^50 ≈ 0.78(파생), γ=0.99에서 ≈ 0.61(파생)이다. 즉 γ=0.995는 "순위 보상을 거의 할인하지 않겠다"는 선택이다. (이 계산은 본 문서 작성 시 추가한 설명이며 spec이 이 근거를 명시하지는 않는다.)

### 1.2 Double DQN — van Hasselt, Guez & Silver (2016) [2]

**핵심 아이디어**
- DQN의 타깃에 쓰이는 `max_a Q(s',a)`는 같은 네트워크로 "행동을 고르고 그 값을 평가"하므로 잡음이 있는 Q 추정에서 **최댓값을 취하며 가치를 과대추정**하는 편향이 생긴다(Q-learning의 알려진 문제를 심층망 상황에서 확인).
- Double Q-learning의 아이디어를 DQN에 적용해 **행동 선택은 온라인 네트워크, 값 평가는 타깃 네트워크**로 분리한다: `y = r + γ Q_target(s', argmax_a Q_online(s',a))`. 네트워크 구조를 추가하지 않고 타깃 식만 바꾸며, 논문은 Atari에서 과대추정이 줄고 일부 게임에서 성능이 오른다고 보고한다.

**본 프로젝트에서의 사용** (plan Task 8)
- 타깃을 위 식으로 계산하되, `argmax`를 **마스크된 상태에서** 한다: `a* = argmax_{a ∈ valid(s')} Q_online(s',a)`, `y = r + γ(1−d) Q_target(s', a*)`. 무효 행동의 Q가 argmax를 오염시키지 않도록 `next_mask`를 쓴다.
- 이 프로젝트에서는 보상이 종료 시점에만 있고 phase마다 유효 행동 수가 매우 다르므로(예: 증강 선택 phase는 3개), 마스크 없는 max는 무효 행동의 임의 Q값에 끌려가는 문제가 더 크다. Double DQN은 이 타깃 계산 안에서 마스크와 같이 쓴다.

### 1.3 PPO — Schulman et al. (2017) [3]

**핵심 아이디어**
- 정책경사 방법의 대표적 실용 알고리즘. 같은 롤아웃 데이터로 여러 epoch 업데이트하고 싶지만 정책이 크게 바뀌면 불안정해지는 문제를, TRPO의 신뢰영역 제약 대신 **클리핑된 대리 목적함수**로 단순하게 푼다.
- 확률비 `r_t(θ) = π_θ(a_t|s_t) / π_old(a_t|s_t)`에 대해 `L = E[min(r_t Â_t, clip(r_t, 1−ε, 1+ε) Â_t)]`를 최대화해, 정책이 이전 정책에서 ε 이상 멀어지는 방향의 이득을 제거한다(논문 기본값 ε=0.2).
- 구현은 보통 가치 손실과 엔트로피 보너스를 합친 `L = L_clip − c1 L_VF + c2 S[π]`를 쓰고, 어드밴티지는 GAE [5]로 추정한다.

**본 프로젝트에서의 사용** (spec §9, plan Task 9)
- 공유 트렁크 + policy/value 헤드의 actor-critic MLP. 설정: `lr=3e-4, γ=0.995, λ=0.95(GAE), clip=0.2, ent_coef=0.01, vf_coef=0.5, n_steps=256(env당), epochs=4, minibatch=512`, advantage 정규화, grad clip 0.5.
- **종료 시 순위 보상**: 에피소드 중 보상이 0이고 끝에서만 순위 보상이 나오므로, 어드밴티지의 거의 전부가 γ·λ로 전파되는 종료 보상에서 온다. 그래서 γ=0.995가 DQN과 같이 중요하다.
- 논문의 ε=0.2, GAE(λ=0.95)는 논문·관례의 기본값과 같은 계열이고, `lr`, `ent_coef`는 spec §10의 하이퍼파라미터 비교 실험(학습률 3개 값, 엔트로피 계수 2~3개 값)에서 바꾼다.
- 행동 마스크는 다음 절의 방식으로 적용하고, **롤아웃 버퍼에 마스크를 저장해 업데이트 때 같은 마스크로 logp·엔트로피를 다시 계산**한다. 저장하지 않으면 확률비 `r_t`의 분모(수집 시 정책)와 분자(업데이트 시 정책)가 서로 다른 행동 집합에서 정규화되어 비가 틀어진다.

### 1.4 무효 행동 마스킹 — Huang & Ontañón (2020, 2022) [4]

**핵심 아이디어**
- 복잡한 규칙의 게임에서는 정책이 낸 행동이 규칙상 무효일 수 있다. 정책경사 알고리즘의 관행은 무효 행동의 **로짓을 큰 음수로 바꿔 softmax에서 제외**(mask out)하고 유효 행동 중에서만 샘플하는 것이다. 이 논문은 그 관행을 (1) 이론적으로 정당화하고, (2) 무효 행동 공간이 커질수록 마스킹이 중요해진다는 것을 실험으로 보이며, (3) 마스킹 방식(예: 학습 후 마스킹 제거)을 비교한다.
- 이론 요지(논문의 설명): 마스크된 로짓에는 그래디언트가 흐르지 않으므로 유효 행동 분포 위의 정책경사가 된다(논문은 이를 "유효한 정책경사"로 정당화). 반면 무효 행동에 패널티를 주는 방식은 무효 행동 공간이 클 때 학습이 어렵다고 비교한다.
- 서지 주의: arXiv 첫 게시는 **2020-06-25**(`arXiv:2006.14171`)이고, 정식 출판은 **FLAIRS-35 (2022)**이다. 이 문서는 지시에 맞춰 "2020"을 병기하고 참고문헌에 두 정보를 모두 적는다.

**본 프로젝트에서의 사용** (spec §7.1, plan Task 4·8·9)
- 행동 공간은 96개 단일 이산 행동이고, **phase마다 유효한 부분집합이 다르다**(라운드 결정은 96개 중 골드·레벨에 따라 가능한 것, 증강 선택은 3개, 아이템 조합은 보유 재료로 가능한 것, 회전초밥은 재료 3종). 항상 최소 한 개가 유효해야 한다는 조건은 `test_every_phase_has_valid_action`으로 검사한다.
- PPO: `masked_logits(x, mask) = x.masked_fill(~mask, −1e9)` 후 `Categorical`. 수집과 업데이트에서 같은 마스크를 쓴다. 마스크 밖 행동의 확률이 1e-6 미만인지 테스트한다(`test_ppo_mask_zero_prob`). 마스크 상수(−1e9)는 우리 구현의 선택이며, softmax 후 확률이 사실상 0이 되는 충분히 큰 음수라는 점이 중요하다.
- DQN: Q에 같은 방식으로 마스크를 씌워 탐험과 greedy를 모두 유효 행동으로 제한한다(§1.1). 이는 정책경사 논문이 직접 다루는 대상이 아니므로 "같은 마스킹 관행의 가치기반 쪽 적용"으로만 서술한다.
- 마스킹은 환경 설계를 가능하게 하는 선택이다: 마스크 없이 무효 행동에 패널티를 주면 보상이 종료 순위 하나뿐인 이 환경에서 패널티가 순위 신호에 섞여 보상 비교 실험(spec §10) 해석이 흐려진다.

### 1.5 (보충) GAE — Schulman et al. [5]
- PPO 구현에서 어드밴티지 추정에 쓴다(spec §9 "GAE"). λ로 편향–분산을 조절하는 n-step 어드밴티지의 지수 가중 평균이다. 서지는 참고문헌 [5]에 두며, **학회 정보는 이 세션에서 확인하지 못해 "미확인"으로 둔다**(arXiv 서지는 확인).

---

## 2. TFT·오토배틀러 대상 RL/AI 선행 사례 (r4 요약)

출처: `docs/research/r4_board_strength_prior_art.md` (조사일 2026-12-04). 원 조사의 신뢰도 표기를 유지한다: [읽음]=본문 확인, [스니펫]=검색 요약만, [미확인]. 아래 arXiv ID(2610.33845)와 날짜는 r4 기재 그대로이며 이 문서 작성 시 별도로 재확인하지 않았다.

| 사례 | 무엇을 추상화했나 | 알고리즘·결과 | 우리와의 차이 |
|---|---|---|---|
| **TFTMuZeroAgent** (silverlight6, GitHub) — https://github.com/silverlight6/TFTMuZeroAgent [읽음] | Set 4 전투 시뮬레이터를 자체 구현. 8인 로비(PettingZoo). 관측은 토큰(보드·특성·벤치·아이템·상점·스칼라), 행동은 `Discrete(55×38)=2090`(보드 28칸·벤치 9·아이템 10·상점 5 등)에 마스크 사용, 라운드당 최대 15행동. 보상은 등수 기반(`winloss`) + 전투 피해(수치 미기재) | 저장소 이름은 MuZero지만 README·문서에 **학습 알고리즘·성능 수치가 없다**(기본 정책은 휴리스틱/랜덤). 작성자 Reddit 글(미러)의 비공식 주장만 있음 | 우리는 포지셔닝·유닛 단위 상점을 없애고 **라운드당 1결정·96행동**으로 줄였다. 수치가 없어 비교 기준선으로 쓸 수 없고, 코드도 표절 규정상 재사용하지 않는다(구조 참고만) |
| **Build, Don't Play** (Ma & Wang, arXiv 2610.33845, 2026-10-24, **미심사 프리프린트**) — https://arxiv.org/html/2610.33845v1 [읽음, 약 80%] | Hearthstone Battlegrounds(8인 오토배틀러). 관측은 엔티티 토큰(최대 56+글로벌 1), 행동 **245개 + 정확한 합법 마스크**, 한 판 약 450 원자 행동. 보상은 종료 등수(수치 미기재) | PPO + 엔티티 트랜스포머(18M). 학습 상대는 self-play가 아니라 상위 플레이어 통계로 만든 보드 라이브러리 7석. 약 **1,900 GPU시간**. 24,576판 평가에서 랜덤 7.97등, 스크립트 봇 7.54등, 최종 에이전트 2.33등·1등 41.5%. **가장 큰 단일 개선은 상대 라이브러리를 실제에 맞춘 것**(2.74→2.65등, 1등 20.9→27.2%) | "마스크 이산행동 + PPO + 종료 등수 보상"이 8인 오토배틀러에서 작동한다는 가장 가까운 선례. 우리 예산은 약 10 GPU시간으로 1/100 이하이므로 주장 범위를 "운영 의사결정 적응"으로 제한. 상대 다양성이 중요하다는 결과에서 랜덤 로비 학습 실험(spec §8, §10)을 도입했다 |
| **Riot GDC 2023** (Ran Cao) — https://www.gdcvault.com/play/1028851/Machine-Learning-Simulating-Teamfight [읽음, 초록만] | 게임 엔진 밖에 자체 TFT 환경을 만들고, **신경망이 전투 결과를 예측해 전투 시뮬레이션을 대체** | 세부(상태·행동·보상·알고리즘·수치)는 회원 전용이라 **미확인** | 우리는 전투를 보드 파워 스칼라와 승리 확률(Bradley–Terry)로 대체한다. 같은 계열("전투를 예측으로 대체")이라 정당화 근거가 되지만, Riot은 학습된 예측기를 쓰고 우리는 설계한 식을 쓴다 |
| **tft-round-prediction** (hubkrieb, GitHub, Set 16) — https://github.com/hubkrieb/tft-round-prediction [읽음] | 양 보드의 기물·별·아이템·위치·특성(증강 제외)으로 **라운드 승패 예측**. 약 480만 PvP 라운드 | 시간순 테스트: XGBoost 정확도 0.722/AUC 0.802, CNN 0.791/0.882, **ViT 0.819/AUC 0.907**. README의 한계: 전투 RNG 때문에 같은 보드도 결과가 갈림 | 전체 정보를 쓴 최고 모델도 승패의 약 82%만 맞힌다. 단일 스칼라 파워를 쓰는 우리 모델은 정보를 훨씬 덜 쓰므로 k(승리 확률의 가파름)는 보수적으로 잡고 {2,3,4} 민감도를 본다(spec §5.5, §6) |
| **Ludus** (EAAI 2022) — https://github.com/nathanielbd/ludus [읽음, README] | 간단한 오토체스. 두 플레이어가 몬스터 팀을 고르고 자동 전투 | 시뮬레이티드 어닐링·라운드로빈으로 카드 밸런스를 파레토 최적화(결과 수치 미확인) | 우리 밸런스 검증(대량 대전→조정, spec §6)과 같은 방법론의 선례 |
| 오픈소스 시뮬레이터 (Hearthstone BG: `BGSimulator`, `hsbg-sim`) | BG 전투/게임 시뮬레이터 | RL 결과 미확인. `BGSimulator`는 "All Rights Reserved"라 재사용 불가 | Gym 환경으로 바로 쓸 수 있는 BG/TFT 시뮬레이터가 없어 **자체 구현**이 필요함을 뒷받침 |
| Super Auto Pets 계열 (`sap-agent`, `sapai-gym`) [스니펫] | Gymnasium + Maskable PPO 스택 | 수치는 스니펫 수준 | 같은 스택(Gymnasium + 마스크 PPO)이 흔하다는 정황. 8인 로비는 아님 |
| **미발견** | Dota Auto Chess/Underlords/오토체스 대상 RL 논문, TFT 대상 학술 논문(arXiv) | — | "선행 연구가 없다"고 단정하지 않고 "**검색으로 찾지 못했다**"로 기술한다 |

**순위 보상 관련 문헌 (r4 §5)** — 직접 대응하는 "배틀로얄/오토배틀러 등수 보상 설계 비교 연구"는 찾지 못했다.

| 문헌 | 내용 | 비고 |
|---|---|---|
| Schmidt et al. (2019), "Self-Play Learning Without a Reward Metric" — https://arxiv.org/abs/1912.07557 [읽음, 초록] | 결과의 전순서만 요구해 수치 보상 균형 조정이 필요 없다 | 2인 자기대국, 한 게임에서만 평가 |
| Zap et al. (2019), "Deep Ordinal Reinforcement Learning" (ECML-PKDD 2019) — https://arxiv.org/abs/1905.02005 [읽음, 초록] | 서수 보상 DQN이 일부 Gym 문제에서 수치 보상과 비슷 | 단일 에이전트 |
| Fernando et al. (2025, v2 2026-06), "Learning Ordinal Response Policies in Rank-Based Stochastic Prize-Collecting Games" — https://arxiv.org/abs/2510.24515 [읽음, 초록] | 전체 순위 + 위상적 이웃 내 위치를 담은 입력이 에이전트 수가 많은 게임에서 더 잘 일반화 | 그래프 라우팅 도메인 |

→ 오토배틀러 사례(BG, TFTMuZeroAgent)는 **종료 등수 중심 보상**을 쓰지만 등수→보상 수치는 어느 쪽도 기재하지 않았다. 우리 비대칭표 `[+1.0, +0.7, +0.45, +0.2, −0.35, −0.65, −1.0, −1.4]`와 대칭 LP표(합계 0)는 "사용자가 설명한 실제 랭크 LP 구조"에 근거한 설계이며 선행 연구로 검증된 값이 아니다. 방향(1~4등 이득, 5~8등 손실, 8등이 5등보다 더 손실)만 Riot 랭크 FAQ와 일치한다(r3 §6, r4 §5).

---

## 3. 시뮬레이터 수치 근거 표

출처: r1(경제·라운드), r2(아이템·증강), r3(기물·전략·LP). 각 행의 "실제 TFT" 열은 조사 시점(2026-12-04) 값이고, "우리 시뮬레이터" 열은 현행 spec(`docs/superpowers/specs/2026-12-04-tft-autobattler-rl-design.md`)이 채택한 값이다. spec은 조사 이후 수치를 갱신했으므로 일부 행은 r1~r3가 지적한 "차이 큼"이 이미 해소돼 있다. 단 config 구현(plan/코드)과의 최종 일치는 이 문서에서 확인하지 않았다.

### 3.1 라운드·게임 길이 (r1 §1.1)

| 항목 | 실제 TFT | 세트·패치 | 우리 시뮬레이터 | 출처 |
|---|---|---|---|---|
| 스테이지 1 | 1-1 오프닝(세트 의존), 1-2~1-4 PvE 3라운드, 피해 없음 | Set 18 | 1-2~1-4 PvE (1-1 캐러셀 없음) | [SenseOS](https://senseos.gg/guides/tft/rounds-and-stages/), [TFT Ninja](https://tft.ninja/guides/game-mechanics/stages) |
| 스테이지 2+ | x-1~x-3 PvP, **x-4 캐러셀**, x-5·x-6 PvP, **x-7 PvE** | Set 18 | 동일 | 위와 같음 |
| 증강 라운드 | 2-1, 3-2, 4-2 (3택 1) | Set 18 | 동일 | 위와 같음, [Riot 19.1 노트](https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-19-1/)에 변경 없음 |
| 캐러셀 순서 | 체력 낮은 플레이어부터(첫 캐러셀 예외 가능) | 구형 자료 포함 | 체력 오름차순 | [Mobalytics](https://mobalytics.gg/blog/tft/tft-guide-how-to-choose-tft-carousel/) (검색 요약만) |
| 1-1 캐러셀 | **없음** (2023-06 Region Portals, 2024-11 Opening Encounters로 대체) | Set 9 이후 | 없음 | r2, [SenseOS](https://senseos.gg/guides/tft/rounds-and-stages/) |
| 게임 종료 | 종료 라운드 중앙값 **6-5**, 93%가 6-2~7-1, 최대 **7-6** | Set 18, Gold~Challenger 110,328판 | 7-6에서 체력순 종료 | [TFTSense 게임 길이](https://tftsense.gg/study-hall/how-long-is-a-tft-game/) |
| 순위별 탈락 라운드(중앙값) | 8등 5-1, 7등 5-2, 6등 5-3, 5등 5-5, 4등 6-1, 3등 6-2, 1·2등 6-5 (스테이지 표기는 파생) | 위와 같음 | 밸런스 검증(spec §6)에서 비교 | 위와 같음 |

### 3.2 경제 (r1 §1.2)

| 항목 | 실제 TFT | 세트·패치 | 우리 시뮬레이터 | 출처 |
|---|---|---|---|---|
| 기본 수입 | 1-2: 2, 1-3: 2, 1-4: 3, 2-1: 4, 2-2부터 **5** | Set 18 (불변) | 동일 (spec §5.2) | [TFT Ninja 경제](https://tft.ninja/guides/game-mechanics/economy-and-gold-management), [TFTSense 경제](https://tftsense.gg/study-hall/tft-economy-guide/) |
| PvP 승리 보너스 | +1 | Set 18 | +1 | 위와 같음 |
| 이자 | 10골드당 +1, 상한 5 | Set 18 | 동일 | TFT Ninja (TFTSense는 상한 5를 Riot이 명시한 페이지를 못 찾았다고 유보) |
| 연승/연패 보너스 | 2~4연속 +1, 5연속 +2, 6+ +3 (승·패 대칭). **2연속 지급 여부는 출처 충돌** — 아래 §4.2 | Set 18 | 동일 (2~4: +1, 5: +2, 6+: +3, spec §5.2) | [TFTSense 연승](https://tftsense.gg/study-hall/tft-streaking-guide/) |
| 리롤 | 2골드 | Set 18 | 2골드 | [TFTSense 레벨링](https://tftsense.gg/study-hall/tft-leveling-guide/) |
| XP 구매 | 4골드 = 4XP (1 XP = 1골드) | Set 18 | 동일 | 위와 같음, Riot 18.2 노트 |
| 패시브 XP | 매 라운드 +2 (Riot 공식 문서 수치는 못 찾음) | 불변으로 알려짐 | +2 (1-3부터 적용으로 정렬, spec §5.2) | [LoL 위키 TFT:Experience](https://wiki.leagueoflegends.com/en-us/TFT:Experience) |
| 판매 환급 | 1코·1성은 원가 전액, 2코↑ 2·3성은 합산 원가 −1 | Set 18 | 동일(합성 기물당 −1, spec §5.2) | [TFT Ninja 경제](https://tft.ninja/guides/game-mechanics/economy-and-gold-management) |
| 시작 골드 | **미확인** | — | — | — |

### 3.3 레벨·XP·상점 (r1 §1.3–1.4)

레벨별 필요 XP(레벨 N−1 → N):

| 레벨 | 1→2 | 2→3 | 3→4 | 4→5 | 5→6 | 6→7 | 7→8 | 8→9 | 9→10 |
|---|---|---|---|---|---|---|---|---|---|
| **Set 19 (19.1)** | 2 | 2 | 6 | 10 | 20 | 36 | **60** | **68** | 68 |
| Set 18 (18.2 이후) | 2 | 2 | 6 | 10 | 20 | 36 | 56 | 68 | 68 |
| 우리 (spec §5.2) | — (시작 레벨 2) | 2 | 6 | 10 | 20 | 36 | 60 | 68 | 최대 레벨 9 |

출처: [tftflow Set 19 표](https://tftflow.com/tables/set19/shop-odds-pool-size-xp-table), [tftflow Set 18 표](https://tftflow.com/tables/set18/shop-odds-pool-size-xp-table), [Riot 19.1 노트](https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-19-1/), [SenseOS XP](https://senseos.gg/guides/tft/xp-per-level/). 세트 간 변동 예: 7→8은 Set 18 18.2에서 60→56, Set 19에서 60으로 복구. 14.9 노트는 8→9를 72→80으로 적었으므로 구값(80)이 아닌 현재 값 68을 기준으로 삼았다(r1).

레벨별 상점 코스트 확률(%, Set 18과 Set 19 동일, 1~5코 순) — 우리 시뮬레이터도 같은 표를 쓴다(spec §5.2):

| 레벨 | 1코 | 2코 | 3코 | 4코 | 5코 |
|---|---|---|---|---|---|
| 3 | 75 | 25 | - | - | - |
| 4 | 55 | 30 | 15 | - | - |
| 5 | 45 | 33 | 20 | 2 | - |
| 6 | 30 | 40 | 25 | 5 | - |
| 7 | 16 | 30 | 43 | 10 | 1 |
| 8 | 15 | 20 | 32 | 30 | 3 |
| 9 | 10 | 17 | 25 | 33 | 15 |
| 10 (우리는 미구현) | 5 | 10 | 20 | 40 | 25 |

출처: tftflow Set 19/18 표(위). 기물당 풀 복제 수는 1코 30 / 2코 25 / 3코 18 / 4코 10 / 5코 9(Set 18·19 동일, [TFTSense 풀](https://tftsense.gg/study-hall/tft-champion-pool-and-odds/)), 상점 슬롯은 5칸. 우리는 같은 복제 수와 슬롯 수를 쓴다.

### 3.4 플레이어 피해 (r1 §1.5, r4 §3)

공식: **피해 = 스테이지 기본 피해 + 상대 생존 기물 수 × 1**(14.8부터 별 수와 무관), 시작 체력 100.

| 스테이지 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8+ |
|---|---|---|---|---|---|---|---|---|
| 실제 기본 피해 (Set 18, 패치 18.7) | 0 | 2 | **6** | **7** | 10 | 12 | 17 | 150 |
| 우리 (spec §5.9) | 0 | 2 | 6 | 7 | 10 | 12 | 17 | — |

출처: [TFT Ninja 피해](https://tft.ninja/guides/game-mechanics/player-damage-calculation), [tftflow 계산기](https://tftflow.com/tables/set18/player-damage-calculator), [TFTSense 연승](https://tftsense.gg/study-hall/tft-streaking-guide/). **Set 19에서 이 표가 바뀌었는지는 확인하지 못했다**(19.1 노트에 변경 언급 없음). 출처 간 충돌: LoL 위키(세트·패치 미명시)는 3:5, 4:7, 5:9, 6:11로 적고, 2023-11 기사는 구 시스템 값이다(r4). r1이 더 최신(Set 18, 18.7)이라 이를 따랐다. 우리 추가항은 `max(1, round(승자 레벨 × clip((승자 파워−패자 파워)/승자 파워, 0, 1)))`로 "생존 기물 수 ≤ 보드 크기(=레벨)"의 근사다.

### 3.5 기물·별 배율·역할 (r3 §1–3)

| 항목 | 실제 TFT | 세트 | 우리 시뮬레이터 | 출처 |
|---|---|---|---|---|
| 코스트별 기물 종류 수 | Set 19: **15/18/16/22/19** (+7코 4종, 해금형), Set 18: **14/13/14/14/10** | Set 18·19 | 코스트당 **6**종 | [tft.ninja Set 19](https://tft.ninja/sets/19), [TFTSense 풀](https://tftsense.gg/study-hall/tft-champion-pool-and-odds/) |
| 별 배율 (HP/AD) | 2성 ×1.8/×1.5, 3성 ×3.24/×2.25 | Set 19 위키 5개 기물 일치 | 전투력 ∝ √(HP×AD): 1성 1 / 2성 **1.64** / 3성 **2.70** | [LoL 위키 TFT:Garen](https://wiki.leagueoflegends.com/en-us/TFT:Garen), [tft.ninja 별](https://tft.ninja/guides/game-mechanics/champions/star-levels) |
| 합성 사본 수 | 3개→2성, 9개→3성 | 불변 | 합성 비모델링(진행도로 근사) | tft.ninja, TFTSense |
| 코스트별 원시 스탯 | 1→5코에서 HP 약 1.8배, AD 약 1.5배(전투력 ≈1.65배, 표본 4~6개, 비단조) | Set 19 위키 표본 | `COST_POWER` 1/1.35/1.8/2.5/3.4 (5코/1코 = 3.4배, 가격 5배와 원시 스탯 1.65배의 중간값으로 잡은 **설계 선택**) | LoL 위키 Set 19 기물 페이지 (r3 표본 집계) |
| 4·5코 3성 | "거의 안 나옴"(4성은 Set 18에 존재, 랭크 11만 판 중 0.46%) | Set 18 | 최대 2성 | [TFTSense 별](https://tftsense.gg/study-hall/tft-star-levels-explained/) |
| 역할 체계 | 피해 유형(Attack/Magic/Hybrid) × 팀 역할(Tank/Fighter/Assassin/Marksman/Caster/Specialist), 최대 18개 | Set 15 이후 | 6역할(AD/AP 딜러, AD/AP 브루저, 순수/CC 탱커). 탱커 2종은 사용자 결정에 의한 우리 고유 분류 | [Riot Roles Revamped](https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/roles-revamped-and-item-changes/) |

스킬(AP) 배율과 1~3코 3성의 추가 보너스 크기는 **미확인**이다(r3). spec의 1~3코 3성 ×1.3 보정은 설계 선택이다.

### 3.6 아이템 (r2 §1–2)

| 항목 | 실제 TFT | 우리 시뮬레이터 | 출처 |
|---|---|---|---|
| 재료 종류 | 기본 8종(B.F. 소드, 곡궁, 쓸데없이 큰 지팡이, 여신의 눈물, 쇠사슬 조끼, 음전자 망토, 거인의 허리띠, 연습용 장갑) + 스패출러(특수) | **3종**: AD / AP / 방어 | [metabot](https://metabot.gg/en/TFT/guides/tft-items-components-recipes-how-to-combine), [metabot Set 18 표](https://metabot.gg/en/TFT/18/items/cheat-sheet) |
| 조합 규칙 | 2개→1개, 순서 무관, 같은 재료 2개 가능. 일반 완성템 36종(Set 19) | 동일 규칙, **6종**(3종 → 6가지 쌍) | [tactics.tools 아이템](https://tactics.tools/info/items) |
| 기물당 보유 한도 | 3개 | 3개 | metabot |
| 중복 장착 | Set 15부터 가능 | 가능 | Riot Roles Revamped |
| 분해·재조합 | 희소 소모품(Remover, Reforger, Anvil)만 존재, 기본 경제에서는 구할 수 없음 | **모델링하지 않음**(`보류` 행동으로 홀딩) | [Riot 14.5 노트](https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-14-5-notes/), [17.2 노트](https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-17-2/) |
| 한 판 재료 총개수 | **미확인**(공개 통계 없음) | PvE·캐러셀·증강으로 공급, 구조만 맞춤 | — |
| PvE 위치 | 1-2~1-4, 이후 x-7 | 동일 | SenseOS |

### 3.7 증강 (r2 §4)

| 항목 | 실제 TFT | 우리 시뮬레이터 | 출처 |
|---|---|---|---|
| 등급 | 실버 < 골드 < 프리즘. 한 라운드의 3개는 같은 등급 | 3등급 도입, 같은 라운드 3개 동일 등급(spec §5.6) | [SenseOS 증강](https://senseos.gg/guides/tft/how-augments-work/) |
| 등급 패턴 분포 | Riot 마지막 공개: **Set 17 17.2** — 프리즘/골드/골드 2%, 프리즘/실버/골드 4%, 프리즘/골드/프리즘 1%, 프리즘/실버/프리즘 1%, 골드/골드/골드 22%, 골드/실버/골드 18% (합 **48%**). **나머지 52%는 비공개**, Set 18/19 분포는 미확인 | 공개 2개(22%, 18%)를 따르고 나머지는 **설계자 선택**(§4.3) | [Riot 17.2 노트](https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-17-2/) |
| 즉시 골드량 | 실버 8~18, 골드 21~33, 프리즘 22~45(+부가효과) (Set 19) | 목돈 +18 기준에 등급 배율 ×0.7/×1.2/×1.9 | [tactics.tools 증강](https://tactics.tools/info/augments) |
| 즉시 XP량 | 실버 10~20, 골드 30 | 급성장 XP +20 | 위와 같음 |
| 무료 리롤 증강 | Rolling For Days(무료 리롤 10), Epic Rolldown(레벨 8 시 20) 등 | **리롤 뭉치**(무료 리롤 10, 골드 환산 20) | 위와 같음 |
| 이자 상한 | 기본 5, 증강으로 7~10 | 이자 확장 5→7 | 위와 같음 |
| 연패형 | Calculated Loss(패배 시 골드 2 + 무료 리롤 1) | 패배의 미학(연패 중 +2골드, 패배 피해 −20%) | 위와 같음 |
| 증강 개별 리롤 | 13.12(2023-06)부터 옵션별 개별 리롤(슬롯당 1회) | **미구현** | [Riot 13.12 노트](https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-13-12-notes/) |
| 증강→순위 효과 통계 | **정량 통계 미확인** (JS 렌더링·403으로 수집 실패, 선택 편향 존재) | 외부 통계를 쓰지 않고 **강제 증강 실험**(spec §6)으로 대체 | senseos, Mobalytics(검색 요약) |

### 3.8 보드 강도·승리 확률 (r4 §1–2)

- 보드 대 보드 승리 확률 **공식은 공개돼 있지 않다**. MetaTFT는 "AI로 라운드 승리 확률을 추정"한다고만 설명한다(https://ghost.metatft.com/how-to-use-the-metatft-app).
- 가장 가까운 정량 근거는 §2의 tft-round-prediction(ViT 정확도 0.819, AUC 0.907, Set 16): 전체 정보를 써도 라운드 승패의 약 82%만 맞힌다. 점수차별 승률은 제공되지 않아 **k를 실데이터로 보정할 수는 없고 합리성 범위만 판단할 수 있다**.
- 우리 식 `P(내 승) = P_me^k / (P_me^k + P_opp^k)`, 기본 k=3. 파워비별 승률(직접 계산):

| 파워비 | k=2 | **k=3 (설계)** | k=4 |
|---|---|---|---|
| 1.1 | 54.8% | 57.1% | 59.4% |
| 1.2 | 59.0% | 63.3% | 67.5% |
| 1.5 | 69.2% | **77.1%** | 83.5% |
| 2.0 | 80.0% | 88.9% | 94.1% |
| 3.0 | 90.0% | 96.4% | 98.8% |

- Lanchester 법칙(Stanescu et al., AIIDE 2015, StarCraft; https://ojs.aaai.org/index.php/AIIDE/article/view/12780 — 서지는 스니펫으로만 확인): 기물 수에 초선형인 집계를 암시한다. **TFT/오토배틀러에 적용한 공개 사례는 찾지 못했다**. 우리는 Σ 기물 파워의 선형 집계를 쓰고 이를 향후 과제로 둔다(spec §10.1).
- Riot 방식(GDC 2023)은 학습된 신경망 전투 예측기로, 우리의 설계 식과 같은 계열의 추상화다.

### 3.9 운영 전략·레벨링 곡선 (r1 §1.6, r3 §5)

| 항목 | 실제 TFT (코칭 자료) | 우리 시뮬레이터 | 출처 |
|---|---|---|---|
| 표준 레벨링 | 2-1 L4, 2-5 L5, 3-2 L6, 4-1 L7(또는 3-5), 4-2 L8, 5-2 L9 | 봇 규칙·분석 기준선으로 사용(spec §5.2) | [TFTComps/Blitz](https://tftcomps.gg/news/tft-leveling-guide/), [TFTSense 레벨링](https://tftsense.gg/study-hall/tft-leveling-guide/) |
| 리롤 레벨 | 1코 L4~5, 2코 L6, 3코 L7, 4코 L8, 5코 L9 ("모든 덱은 리롤 덱이고 롤하는 레벨만 다르다") | 라인 3종(리롤/4코/고밸류)은 이 축의 3구간 | [TFTSense 리롤](https://tftsense.gg/study-hall/tft-reroll-guide/) |
| 슬로우롤 | 50골드를 넘는 만큼만 롤 | 리롤 기준 "50 초과분만" | TFTSense 롤링 가이드 |
| 빠른 8 | 4-1/4-2에 50골드+ 들고 L8 + 롤다운 | 4코봇: 4-1 전후 L8 후 20까지 리롤 | [TFT Ninja 경제](https://tft.ninja/guides/game-mechanics/economy-and-gold-management), TFTComps |
| 빠른 9 | 5-1/5-2에 L9. "건강하고 골드가 풍부할 때만", 위험이 큼 | 고밸류봇: 5-2 L9 | [TFTSense fast-9](https://tftsense.gg/study-hall/tft-fast-9-guide/) |
| 연패 운영 | 2단계에서 시작, 끝낼 라운드를 정해 둠, 체력 30~40이면 중단. 이득: 연패 골드 + 이자 + 캐러셀 우선(낮은 체력부터) | 보드 파워 ×0.5의 `연패` 행동, 캐러셀 체력 오름차순 | [TFT Ninja loss-streaking](https://tft.ninja/guides/strategy/loss-streaking), TFTSense 연승 |
| 체력 관리 | "질 수 있는 판이 2번 남았을 때 롤다운" (필자 판단, Riot 수치 아님) | 봇 규칙: `체력 ≤ 2×(다음 스테이지 기본 피해+5)`이면 리롤 기준 20으로 | [TFTSense HP](https://tftsense.gg/study-hall/tft-hp-management/) |
| 피벗 | 3~4단계가 이상적 창, 5단계 이후는 절반 가진 것만 | 매 라운드 피벗 가능하나 이전 투자 일부만 이전 | [TFT Ninja pivoting](https://tft.ninja/guides/strategy/pivoting) |
| 실제 사용 비율 | **미확인** | — | — |

### 3.10 랭크 LP와 보상표 (r3 §6, r4 §5)

| 항목 | 내용 | 출처 |
|---|---|---|
| 공식 규칙 | "4등 이상으로 끝내면 LP를 잃지 않고, 5등 이하로 끝내면 LP를 얻지 않는다." **순위별 LP 수치 표는 공식 미공개** | [Riot 랭크 FAQ](https://support.riotgames.com/en-us/tft/account/teamfight-tactics-ranked-faq) (2026-03-10 기준) |
| 서드파티 추정(중점) | 1등 +40, 2등 +30, 3등 +20, 4등 +10, 5등 −10, 6등 −20, 7등 −30, 8등 −42.5 (사이트 스스로 "정확한 값은 다름"). 다른 서드파티는 1등 +60~90, 8등 −70~−90으로 **출처 간 합의 없음** | [tft.ninja LP](https://tft.ninja/guides/ranked/tiers-and-lp) |
| MMR 영향 | Riot은 MMR 수치·공식을 공개하지 않음(영향은 **미확인**) | [TFTSense MMR](https://tftsense.gg/study-hall/tft-mmr-explained/) |
| "순방" | 한국 커뮤니티 용어(4등 이내 방어). 웹 출처에서 정의는 **미확인**, 사용자 설명 및 Riot 규칙(4등 이상은 LP를 잃지 않음)과 일치 | Riot 랭크 FAQ |
| 우리 보상표 | 랭커식 비대칭 `[+1, +.7, +.45, +.2, −.35, −.65, −1, −1.4]`(합계 −1.05)와 대칭 LP `[+1, +.71, +.43, +.14, −.14, −.43, −.71, −1]`(합계 0). 방향만 공식 규칙과 일치하고 **수치는 사용자 설명 기반**이다 | spec §7.3 |

---

## 4. 추상화 비율과 가정

### 4.1 추상화 비율 표

| 항목 | 실제 TFT | 우리 시뮬레이터 | 비율·영향 |
|---|---|---|---|
| 코스트별 기물 종류 수 | Set 18: 14/13/14/14/10, Set 19: 15/18/16/22/19 (코스트당 10~22) | 6/6/6/6/6 | 1/1.7(5코 Set 18)~1/3.7(4코 Set 19) |
| 기물 종류 총수 | Set 18: 65, Set 19: 94 | 30 | Set 18의 약 46%, Set 19의 약 32% |
| 코스트별 풀 총량(복제) | Set 18: 420/325/252/140/90 (합 1,227), Set 19: 450/450/288/220/171 (합 1,579) | 180/150/108/60/54 (6종 × 복제 수 30/25/18/10/9, 합 552) | Set 18의 약 45% |
| 기물당 복제 수 | 30/25/18/10/9 | 30/25/18/10/9 | 동일 |
| 상점 슬롯 | 5 | 5 | 동일 |
| 상점 적중률 | 특정 기물이 한 슬롯에 나올 확률 = 코스트 확률 ÷ 종류 수. 예: 2코 L6 Set 18 3.1% | 보정 없이 두면 6.7%(약 2.2배). 이를 막으려고 **상점 희석**(`6/N_DISTINCT`)을 도입(spec §5.4), `N_DISTINCT={14,13,14,14,10}`(Set 18) | 희석 적용 시 특정 기물 적중률은 실제와 같고 풀 총량·경합은 다름. 밸런스 게이트에서 못 맞추면 되돌리고 한계로 기록 |
| 최대 레벨 | 10 (L10 5코 25%) | **9** | 대부분의 판이 9에서 끝남(평균 최종 레벨 8.18, 조합별 6.09~9.75 — [SenseOS](https://senseos.gg/guides/tft/rounds-and-stages/)) |
| 재료 종류 | 8종(+특수) | 3종 | 1/2.7 |
| 완성템 종류 | 36종(일반) | 6종 | 1/6 |
| 증강 풀 | 수백 개(Set 18 400개 항목) | 15종 | 의도적 축소 |
| 별 합성 | 3→2성, 9→3성 | **없음**(라인 진행도로 근사) | 비목표 |
| 기물 역할 | 피해 유형 × 팀 역할 최대 18 | 6 | 1/3 |
| 포지셔닝·시너지 | 위치·특성 breakpoint(계단식) | 없음/연속식 시너지 | 비목표 |
| 전투 | 시간 기반 자동 전투 | 보드 파워 Bradley–Terry 승률 | 학습된 예측기(Riot)와 같은 계열의 추상화 |
| 결정 단위 | 라운드 내 수십 번의 행동 | **라운드당 1복합 결정(96행동)** | TFTMuZeroAgent 2090행동, BG 245행동과 대비 |

### 4.2 출처 충돌·미확인 목록

| 항목 | 상태 | 처리 |
|---|---|---|
| **연승/연패 보너스** | 2연속 +1 포함(TFTSense, Riot 14.8 노트 인용) vs 3~4연속 +1부터(TFT Ninja, 구형 정보로 판단). r4는 위키 현행 목록 "3–4:+1, 5:+2, 6+:+3"도 보고. 10.8의 "2–3(1g), 4(2g), 5+(3g)"는 구방식 | spec은 2~4:+1, 5:+2, 6+:+3 채택. **충돌을 보고서에 한 줄로 기록**하고 연패 운영 결과가 표에 의존하는지 확인(r4 제안 3) |
| 패배 피해 기본값 | 3스테이지 6 vs 5, 4스테이지 7 vs 8 등 출처마다 다름. Set 19 변경 여부 확인 못 함 | spec은 Set 18(18.7) 값 6/7 채택 |
| 시작 골드, 패시브 XP의 공식 수치 | 미확인 | 위키·가이드 값(패시브 +2) 사용 |
| PvE가 연속 길이를 늘리는지 | 미확인 | — |
| 한 판 평균 재료 개수, PvE 드랍 기대값 | 미확인(공개 통계 없음) | 구조만 맞춤, 보고서에 명시 |
| Set 18/19 증강 등급 분포, 증강 리롤 총 횟수 | 미확인 | §4.3 |
| Set 18/19에서 체력 하위 앤빌 보정 유지 여부 | 미확인 | 캐러셀 우선권만 모델링 |
| 증강별 평균 등수 통계 | 수집 실패(선택 편향 있음) | 외부 통계 대신 강제 증강 실험 |
| 첫 캐러셀 순서 규칙, Set 19의 기물 수 표가 해금 기물을 포함하는지 | 미확인 | — |
| 스킬(AP) 배율, 3성 특수 보너스, 상위권 사용 비율 | 미확인 | 별 배율은 HP/AD만 반영(한계) |
| 탑 플레이어 순방·평균 등수 목표치 | 미확인 | — |

### 4.3 설계자 가정 (실제와 다를 수 있는 것)

1. **증강 등급 패턴 중 Riot 비공개 부분은 설계자 선택**이다. 공개된 것은 골드·골드·골드 22%, 골드·실버·골드 18%와 프리즘 포함 4개 패턴 합 8%(Set 17, 17.2 기준)뿐이고, 합 48%를 제외한 나머지 52%는 설계 선택이다(spec §5.6의 실버·골드·골드 20% 등은 우리가 정함). Set 18/19 분포는 확인하지 못했다.
2. **랜덤 재료 비율 AD : AP : 방어 = 3 : 2 : 3**은 "실제 재료 8종이 균등 드랍"이라는 **확인되지 않은 가정**에서 나왔다(AD계 3종, AP계 2종, 방어계 3종으로 묶음). 이 가정이 틀리면 AP 캐리의 재료 희소성이 달라진다.
3. **분해 도구 미모델링**: Item Remover·Reforger·Anvil 등은 희소 소모품이라 모델링하지 않고 `보류` 행동으로 대체했다.
4. **증강 개별 리롤 미구현**(13.12부터 실제 존재).
5. **연승 보너스 출처 충돌**(§4.2). 현재 표는 2~4:+1, 5:+2, 6+:+3이며 2연속 지급이 틀렸다면 연패 운영의 골드 이득이 약간 작아진다.
6. **BT의 k=3은 근거가 약하다.** 공개된 승률 공식이 없고 최고 모델도 82% 정확도라, k∈{2,3,4} 민감도 실험으로 "k에 얼마나 민감한가"를 보고한다.
7. **보상표 수치**는 사용자가 설명한 랭크 LP 구조에 기반하며 Riot의 공식 LP 표가 없어 선행 연구로 검증되지 않았다.
8. **상대는 규칙 봇 7명**(self-play 아님). 상대 다양성이 결과에 큰 영향을 준다는 선행 결과(BG 연구)에 따라 랜덤 로비 학습 실험을 포함한다.
9. **수치 기준 세트가 섞여 있다**: Set 19(19.1)가 가능한 곳은 Set 19, 나머지는 Set 18(패치 18.1~18.7). 상점 확률·XP·피해 표는 세트·패치에 따라 바뀌므로 보고서에는 "수치 기준 Set 19 패치 19.1, 일부 Set 18"으로 적는다.

---

## 5. 참고문헌

(보고서 PPT 마지막 슬라이드에 옮겨 쓸 형식. 논문 [1]~[5], 선행 사례·문헌 [6]~[11], 게임 수치 출처 [12]~[26])

### 5.1 알고리즘 논문

[1] Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529–533. https://doi.org/10.1038/nature14236

[2] van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. In *Proceedings of the 30th AAAI Conference on Artificial Intelligence (AAAI-16)* (AAAI Conference on Artificial Intelligence, 30(1)). https://doi.org/10.1609/aaai.v30i1.10295 — arXiv:1509.06461 (https://arxiv.org/abs/1509.06461). (쪽 번호: 미확인)

[3] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347. https://arxiv.org/abs/1707.06347 (학회·저널 출판본 없음)

[4] Huang, S., & Ontañón, S. (2020). A closer look at invalid action masking in policy gradient algorithms. arXiv preprint arXiv:2006.14171 (2020-06-25). https://arxiv.org/abs/2006.14171. 정식 출판: *Proceedings of the 35th International FLAIRS Conference* (The International FLAIRS Conference Proceedings, 35), 2022. https://doi.org/10.32473/flairs.v35i.130584

[5] Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2015). High-dimensional continuous control using generalized advantage estimation. arXiv preprint arXiv:1506.02438. https://arxiv.org/abs/1506.02438 (학회 출판 정보: 미확인)

### 5.2 TFT·오토배틀러 선행 사례와 순위 보상 문헌

[6] Ma & Wang (2026). Build, Don't Play. arXiv:2610.33845 (2026-10-24, 미심사 프리프린트). https://arxiv.org/html/2610.33845v1 — r4 조사 기재, 이 문서 작성 시 서지 재확인은 하지 않음. (저자 전체 이름: 미확인)

[7] silverlight6. TFTMuZeroAgent [GitHub 저장소]. https://github.com/silverlight6/TFTMuZeroAgent

[8] Cao, R. (2023). Machine Learning: Simulating Teamfight [GDC 2023 발표, Riot Games]. GDC Vault. https://www.gdcvault.com/play/1028851/Machine-Learning-Simulating-Teamfight (회원 전용, 초록만 확인)

[9] hubkrieb. tft-round-prediction [GitHub 저장소, TFT Set 16 라운드 승패 예측]. https://github.com/hubkrieb/tft-round-prediction

[10] Ludus [GitHub 저장소, EAAI 2022]. https://github.com/nathanielbd/ludus (논문 서지: 미확인)

[11] 순위 보상 관련: Schmidt et al. (2019), Self-Play Learning Without a Reward Metric, arXiv:1912.07557 (https://arxiv.org/abs/1912.07557); Zap et al. (2019), Deep Ordinal Reinforcement Learning, ECML-PKDD 2019, arXiv:1905.02005 (https://arxiv.org/abs/1905.02005); Fernando et al. (2025), Learning Ordinal Response Policies in Rank-Based Stochastic Prize-Collecting Games, arXiv:2510.24515 (https://arxiv.org/abs/2510.24515). (r4 조사 기재, 초록 수준으로 읽음. 저자 전체 이름: 미확인)

[12] Stanescu, M., et al. (2015). Lanchester 감쇄 모델을 쓴 StarCraft 전투 결과 예측. AIIDE 2015. https://ojs.aaai.org/index.php/AIIDE/article/view/12780 (r4: 서지는 스니펫으로만 확인, 정확한 제목·저자: 미확인)

### 5.3 게임 수치 출처 (Riot 공식)

[13] Riot Games. Teamfight Tactics Patch 19.1 Notes (2026-12-01). https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-19-1/

[14] Riot Games. Roles Revamped and Item Changes (Set 15, 2025-07-15). https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/roles-revamped-and-item-changes/

[15] Riot Games. Teamfight Tactics Patch 17.1 / 17.2 Notes (Set 17 증강 등급 분포: 17.2, 2026-04-28). https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-17-1/ , https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-17-2/

[16] Riot Games. Teamfight Tactics Patch 13.12 / 14.5 / 18.1 / 18.6 Notes. https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-13-12-notes/ , https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-14-5-notes/ , https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-18-1 , https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-18-6/

[17] Riot Games Support. Teamfight Tactics Ranked FAQ (2026-03-10 기준). https://support.riotgames.com/en-us/tft/account/teamfight-tactics-ranked-faq

### 5.4 게임 수치 출처 (서드파티·위키)

[18] tftflow. Set 19 / Set 18 Shop Odds, Pool Size & XP Table; Set 18 Player Damage Calculator. https://tftflow.com/tables/set19/shop-odds-pool-size-xp-table , https://tftflow.com/tables/set18/shop-odds-pool-size-xp-table , https://tftflow.com/tables/set18/player-damage-calculator

[19] TFT Ninja. Stages; Economy and Gold Management; Player Damage Calculation; Ranked Tiers and LP; Star Levels; Champion Pool; Set 19; 전략 가이드(loss-streaking, rolling-strategy, when-to-level, pivoting). https://tft.ninja/guides/game-mechanics/stages , https://tft.ninja/guides/game-mechanics/economy-and-gold-management , https://tft.ninja/guides/game-mechanics/player-damage-calculation , https://tft.ninja/guides/ranked/tiers-and-lp , https://tft.ninja/guides/game-mechanics/champions/star-levels , https://tft.ninja/guides/game-mechanics/champions/champion-pool , https://tft.ninja/sets/19 , https://tft.ninja/guides/strategy/loss-streaking , https://tft.ninja/guides/strategy/rolling-strategy , https://tft.ninja/guides/strategy/when-to-level , https://tft.ninja/guides/strategy/pivoting

[20] TFTSense. How long is a TFT game; TFT Economy; Streaking; Leveling; Champion Pool and Odds; Reroll; Fast 9; HP Management; Star Levels; MMR. https://tftsense.gg/study-hall/how-long-is-a-tft-game/ , https://tftsense.gg/study-hall/tft-economy-guide/ , https://tftsense.gg/study-hall/tft-streaking-guide/ , https://tftsense.gg/study-hall/tft-leveling-guide/ , https://tftsense.gg/study-hall/tft-champion-pool-and-odds/ , https://tftsense.gg/study-hall/tft-reroll-guide/ , https://tftsense.gg/study-hall/tft-fast-9-guide/ , https://tftsense.gg/study-hall/tft-hp-management/ , https://tftsense.gg/study-hall/tft-star-levels-explained/ , https://tftsense.gg/study-hall/tft-mmr-explained/

[21] SenseOS. Rounds and Stages; XP per Level; How Augments Work. https://senseos.gg/guides/tft/rounds-and-stages/ , https://senseos.gg/guides/tft/xp-per-level/ , https://senseos.gg/guides/tft/how-augments-work/

[22] TFTComps / Blitz. TFT Leveling Guide. https://tftcomps.gg/news/tft-leveling-guide/

[23] tactics.tools. Set 19 Items; Augments. https://tactics.tools/info/items , https://tactics.tools/info/augments

[24] metabot. TFT Items: Components & Recipes; Set 18 Items Cheat Sheet. https://metabot.gg/en/TFT/guides/tft-items-components-recipes-how-to-combine , https://metabot.gg/en/TFT/18/items/cheat-sheet

[25] League of Legends Wiki. TFT:Experience; TFT:Gold; TFT:Garen(Set 19 기물 페이지); Teamfight Tactics (game). https://wiki.leagueoflegends.com/en-us/TFT:Experience , https://wiki.leagueoflegends.com/en-us/TFT:Gold , https://wiki.leagueoflegends.com/en-us/TFT:Garen , https://wiki.leagueoflegends.com/en-us/Teamfight_Tactics_%28game%29 (직접 접근 403인 페이지는 r1~r4가 검색 요약으로만 확인)

[26] MetaTFT. How to use the MetaTFT app. https://ghost.metatft.com/how-to-use-the-metatft-app ; Mobalytics. TFT Carousel Guide. https://mobalytics.gg/blog/tft/tft-guide-how-to-choose-tft-carousel/ (검색 요약만)

### 5.5 조사 원문 (이 repo)

- `docs/research/r1_economy_rounds.md`, `r2_items_augments.md`, `r3_units_strategy.md`, `r4_board_strength_prior_art.md` (2026-12-04, Orca 조사 워커)
