# R4. 보드 강도·승리 확률 연구와 TFT/오토배틀러 AI 선행 사례

- 조사일: 2026-12-04 / 조사 워커: R4 (task_66865dc3a329)
- 대상 spec·plan: `docs/superpowers/specs/2026-12-04-tft-autobattler-rl-design.md`, `docs/superpowers/plans/2026-12-04-tft-autobattler-rl.md`
- **세트 현황**: TFT Set 19 "Prismatic Tour"가 2026-12-02~03경 라이브(Inven Global 기사: PBE 11/17, 라이브 12/2; LoL 위키 TFT 문서 infobox "Current Version(s) 19.1"). 직전 완결 세트는 Set 18. 아래 TFT 수치의 "최근 세트"는 위키가 가리키는 현재 값이며, 위키 본문이 세트·패치를 명시하지 않는 값은 그렇게 표시했다.
- **신뢰도 표기**: [읽음] = 페이지 본문을 직접 읽음 / [스니펫] = 검색 결과 요약만 봄(원문 미열람) / [미확인] = 확인 못함. 추측은 적지 않았다.
- **한계**: GDC Vault 발표는 회원 전용이라 초록만 읽었다. MetaTFT의 Boardle Reddit 원문은 미러 사이트 DNS 실패로 못 읽었다. 관련 논문은 대부분 초록 수준으로만 읽었다.

---

## 조사 결과

### 1. 보드 강도 ↔ 전투 승리 확률

| 항목 | 내용 | 세트/시점 | 출처 · 신뢰도 |
|---|---|---|---|
| MetaTFT 승리 확률 | 앱이 "AI로 라운드 승리 확률을 추정"한다고만 설명. 모델·입력·정확도는 미공개. 매치 히스토리에서 스테이지별 "board strength"를 볼 수 있으나 공식은 없음. | 2023-08 글 | https://ghost.metatft.com/how-to-use-the-metatft-app [읽음] |
| MetaTFT Boardle | 실제 보드 두 개를 보고 어느 쪽이 이기는지 맞히는 Wordle식 미니게임(2024-05 출시). 데이터는 MetaTFT 앱 사용자 데이터라고 작성자가 댓글로 확인. 점수가 "실제 승자"와 "모델 추정 확률" 중 무엇 기준인지는 공식 답을 못 찾음. | 2024-05 | https://redlib.hackliberty.org/r/CompetitiveTFT/comments/1cxdysi/a_tool_to_practice_your_board_strength_skills [스니펫, 원문 미열람] |
| 공개된 승리 확률 공식 | **없음.** MetaTFT, Blitz, tactics.tools 어디서도 보드 대 보드 승리 확률 공식을 찾지 못했다(spec §5.5의 기존 결론과 같음). | — | 검색 다수 [미확인] |
| 라운드 승패 예측 모델 (오픈소스) | Set 16, 2025-12~2026-02(패치 16.1~16.4), 전 지역, **약 480만 PvP 라운드**(≈25.8만 판). 입력: 양 보드의 기물·별·아이템·위치·특성(증강은 제외). 라벨: 라운드 승패(PvE·스테이지 1 제외). 시간순 80/10/10 분할 테스트 결과: XGBoost(기물 목록+보드 코스트) 정확도 0.722, AUC 0.802, logloss 0.537, Brier 0.181 / CNN 0.791, 0.882, 0.434, 0.142 / **ViT 0.819, AUC 0.907, logloss 0.381, Brier 0.124**. README의 한계: "전투 RNG(치명타·타겟·스킬 분산) 때문에 같은 보드도 결과가 갈린다", 보정(calibration) 곡선·점수차별 정확도는 없음. | Set 16 | https://github.com/hubkrieb/tft-round-prediction [읽음] |
| 판 단위 예측 (참고) | 승패 대신 최종 등수 예측: 8구간 정확도 약 0.31, 1–4/5–8 이진화 시 약 0.80. 소규모 개인 프로젝트. | 미확인 | https://github.com/rndmagtanong/ph_tft [스니펫] |
| Lanchester 법칙 | 제곱 법칙: 사거리 사격·집중 사격 전투에서 전력은 병력 수의 제곱에 비례(개체 전투력에는 선형). 선형 법칙은 근접전. Stanescu 등(AIIDE 2015)이 StarCraft 전투 결과 예측에 Lanchester 감쇄 모델을 쓰고 시뮬레이터 데이터로 계수를 학습. **TFT·오토배틀러에 Lanchester를 적용한 공개 사례는 못 찾았다.** | 2015 (StarCraft) | https://ojs.aaai.org/index.php/AIIDE/article/view/12780 (서지 확인 [스니펫]), https://en.wikipedia.org/wiki/Lanchester%27s_laws [스니펫] |
| Riot 내부 방식 | GDC 2023(Ran Cao, Riot): 게임 엔진 밖에 자체 TFT 환경을 만들고, **신경망이 전투 결과를 예측**해 전투 시뮬레이션을 대체. 높은 실력의 에이전트를 학습시켰다고 소개. 상태·행동·보상·알고리즘·수치는 회원 전용이라 [미확인]. | 2023 | https://www.gdcvault.com/play/1028851/Machine-Learning-Simulating-Teamfight [읽음, 초록만] |
| 보드 가치(골드 가치·별·아이템) | 권위 있는 "골드 가치 공식"은 못 찾음. 커뮤니티 가이드의 정성적 서술만 확인: 3성 2코가 3성 1코보다 훨씬 강해 2코 리롤은 아이템 요구가 덜 엄격(Mobalytics Set 13 가이드). 3성 = 사본 9장. 별 배율(2성 체력 ×1.8·공격력 ×1.5 등)은 spec §5.3 인용이며 본 조사에서 재확인하지 못함. | Set 13, 16, 18 | https://mobalytics.gg/blog/tft/set-13-2-cost-reroll-guide/ [스니펫] |

**해석**:
- 전체 정보(위치·아이템·특성)를 쓴 최고 모델도 라운드 승패의 약 82%만 맞힌다. 전투는 보드로 크게 결정되지만 RNG가 크다. 단일 스칼라 "파워"로 승패를 가르는 우리 모델은 정보를 훨씬 덜 쓰므로 유효 확률은 더 평탄(k가 작음)해야 하는 방향이다.
- 정확도 0.82는 "분류 정확도"일 뿐, "파워비 1.5배일 때 승률 X%"를 직접 알려주지 않는다(점수차별 분석 없음). 따라서 BT의 k를 실데이터로 **보정할 수는 없고, 합리성 범위만 판단할 수 있다.**

### 2. 승리 확률 모델(Bradley–Terry)과 파워비

우리 식 `P = Pa^k / (Pa^k + Pb^k)`의 계산 결과 (직접 계산):

| 파워비 | k=2 | **k=3 (설계)** | k=4 |
|---|---|---|---|
| 1.1 | 54.8% | 57.1% | 59.4% |
| 1.2 | 59.0% | 63.3% | 67.5% |
| 1.3 | 62.8% | 68.7% | 74.1% |
| 1.5 | 69.2% | **77.1%** | 83.5% |
| 2.0 | 80.0% | 88.9% | 94.1% |
| 3.0 | 90.0% | 96.4% | 98.8% |

### 3. 패배 피해 (Player damage)

| 항목 | 값 | 세트/패치 | 출처 · 신뢰도 |
|---|---|---|---|
| 현재 위키 공식 | 패배 피해 = 스테이지 기본 피해 + **생존 적 기물 1기당 1**, 최소 1. 기본 피해: 스테이지 1:0, 2:2, 3:5, 4:7, 5:9, 6:11, 7:17, 8:150. 상한 없음(미기재). | 위키는 세트·패치 미명시(infobox 19.1) | https://wiki.leagueoflegends.com/en-us/Teamfight_Tactics_%28game%29 [읽음] |
| 구 방식(상충) | 기물 코스트·별 기반 피해 + 생존 기물당 2 + 스테이지 기본(0,0,2,3,5,8,15). 위키 값과 불일치. 2023-11 글이라 구 시스템일 가능성이 크다. | 2023 | https://theglobalgaming.com/lol/how-does-damage-work-in-tft [읽음] |
| 패치 10.6 | 기물당 피해가 코스트·별과 무관하게 +1로 변경 | Set 3 시기 | Riot 패치 10.6 링크 [스니펫]. 본문 미열람 |
| Set 11(14.8) 가이드 | 스테이지 2:2, 3:5, 4:8, 5:10 + 기물당 1 — 위키 값과 다름 | Set 11 | tacter 글 (URL 404, [스니펫]만) |

### 4. TFT/오토배틀러 RL·AI 선행 사례

| 사례 | 환경 추상화 (상태·행동·보상) | 알고리즘 · 규모 · 결과 | 우리에게 주는 시사점 |
|---|---|---|---|
| **TFTMuZeroAgent** (silverlight6) — https://github.com/silverlight6/TFTMuZeroAgent [읽음] | Set 4 전투 시뮬레이터(자체 구현). 8인 로비(PettingZoo), 포지셔닝·아이템·단일 플레이어 서브 환경 별도. 관측은 토큰(보드·특성·벤치·아이템·상점·스칼라). 행동은 `Discrete(55×38)=2090`(보드 28칸·벤치 9·아이템 10·상점 5·패스·레벨업·리롤 → 보드/벤치/판매)이고 마스크 사용, 라운드당 최대 15행동. 보상 `winloss`("등수 기반; 1등이 최고") + 전투 피해가 `player.reward`에 더해짐(구체 값 미기재). | 저장소 이름은 MuZero지만 **README/문서에 학습 알고리즘·성능 수치가 없음**("Bring your own model", 기본 정책은 휴리스틱/랜덤). 작성자 Reddit 글(미러)은 "규칙·합법 행동 정보 없이 self-play로 학습한 첫 순수 RL, 하루 학습 후 체력 낮을 때 행동을 더 많이 한다"는 비공식 주장. Apache-2.0, 735커밋, 별 234. | ① 완전 재현은 행동 2090개·위치 포함으로 무거워, 저자도 포지셔닝/아이템/단일 플레이어로 쪼갰다 → 우리의 라운드당 1결정·96행동 추상화는 정당화 가능. ② 행동 마스크는 표준. ③ 검증 가능한 성능 수치가 없으므로 "비교 기준선"으로 쓸 수 없다. ④ 코드 재사용 금지(표절 규정)이므로 구조 참고만. |
| **Build, Don't Play** (Ma & Wang, arXiv 2610.33845, 2026-10-24, 미심사 프리프린트) — https://arxiv.org/html/2610.33845v1 [읽음, 약 80%] | Hearthstone Battlegrounds(8인 오토배틀러). 부분관측 확률 게임, "terminal utility of the placement". 관측은 엔티티 토큰(미니언·손패·상점·상대, 최대 56+글로벌 1). 행동 **245개 + 정확한 합법 마스크**(구매·판매·리롤·업그레이드 등), 한 판 약 450 원자 행동. 보상 값·셰이핑은 **미기재**(등수는 보조 헤드와 평가 지표로만 언급). | PPO + 엔티티 트랜스포머(18M). 학습 상대는 self-play가 아니라 "상위 플레이어 통계로 만든 보드 라이브러리 7석". 스테이지당 약 3.1억 결정(57만 판), 23 스테이지 약 **1,900 GPU시간**. 시뮬레이터: 스크립트 봇 8인 한 판 3.6–5.3 ms(코어 1개). 24,576판 평가: 랜덤 7.97등, **스크립트 봇 7.54등**, 초기 에이전트 3.40등/1등 1.9% → 최종 2.33등/1등 41.5%. 가장 큰 단일 개선은 **상대 라이브러리를 실제에 맞춘 것**(2.74→2.65등, 1등 20.9→27.2%). | ① 8인 오토배틀러에서 "마스크 이산행동 + PPO + 종료 등수 보상"이 작동한다는 가장 가까운 선례. ② **상대 현실성/다양성이 가장 큰 효과** → 우리의 규칙 봇 7명 로비가 학습 결과를 좌우할 수 있음(제안 2). ③ 우리 예산(약 40회×15분 ≈ 10 GPU시간)은 이 연구의 1/100 이하이므로 추상화와 소규모 결론("적응 행동이 나타나는가")에 맞춰 주장 범위를 제한해야 함. ④ 스크립트 봇이 랜덤과 거의 같은 7.54등 → 규칙 봇 강도 자체도 검증 대상. |
| Riot GDC 2023 (Ran Cao) [읽음, 초록] | 엔진 밖 자체 환경 + 신경망 전투 예측으로 시뮬레이션 대체 | 세부 [미확인] | 추상 시뮬레이터로 RL을 돌리는 방식 자체가 Riot의 방식과 같은 계열이라는 정당화 근거. 보고서에는 "전투를 스칼라 확률로 대체"를 같은 맥락으로 소개 가능. |
| Ludus (EAAI 2022) — https://github.com/nathanielbd/ludus [읽음, README] | 간단한 오토체스(두 플레이어가 몬스터 팀을 고르고 전멸까지 자동 전투) | 시뮬레이티드 어닐링·라운드로빈으로 카드 밸런스를 파레토 최적화. 결과 수치 [미확인] | 우리 Task 6 밸런스 검증(대량 대전 → 조정)과 같은 방법론의 선례. |
| 오픈소스 시뮬레이터 (Hearthstone BG) | `BGSimulator`(영웅 제외, "All Rights Reserved" → 재사용 불가), `hsbg-sim`(전투 전용) | RL 결과 [미확인] | Gym 환경으로 바로 쓸 수 있는 BG/TFT 시뮬레이터는 없음 → 자체 구현 필요성 정당화. |
| Super Auto Pets 계열 | `sap-agent`(Maskable PPO + Gymnasium), `sapai-gym` 등 | [스니펫] 수준 | 같은 스택(Gymnasium + 마스크 PPO)이 흔함. 8인 로비는 아님. |
| 관련성 낮음 | TABX(ICML 2026, JAX 2D 전투 샌드박스, 오토배틀러 아님), MARL-BattleGrounds(5v5 팀 데스매치, 오토배틀러 아님) | — | 벡터화 시뮬레이터 설계 참고 정도. |
| **미발견** | Dota Auto Chess/Underlords/오토체스 대상 RL 논문, TFT 대상 학술 논문(arXiv) | — | 검색으로 찾지 못함. "선행 연구가 거의 없다"고 단정하지는 말고 "찾지 못했다"로 기술할 것. |

### 5. 다수 플레이어 순위 게임의 보상

| 항목 | 내용 | 출처 · 신뢰도 |
|---|---|---|
| TFT 랭크 LP 구조 (Riot 공식) | 1–4등만 LP를 얻고 5–8등은 잃을 수 있음. 1등은 2등보다 더 얻고 8등은 5등보다 더 잃는다. **등수별 LP 수치는 공식 미공개**(커뮤니티 표는 출처 불명), 실제 증감은 MMR에 따라 판마다 달라짐. | https://support.riotgames.com/en-us/teamfight-tactics/account/teamfight-tactics-ranked-faq [스니펫] |
| 순서만 쓰는 보상 | "Self-Play Learning Without a Reward Metric"(Schmidt 외, 2019): 결과의 전순서만 요구해 수치 보상 균형 조정이 불필요. 2인·자기대국, 한 게임에서만 평가. | https://arxiv.org/abs/1912.07557 [읽음, 초록] |
| 서수 Deep RL | "Deep Ordinal Reinforcement Learning"(Zap 외, ECML-PKDD 2019): 서수 보상 DQN이 일부 Gym 문제에서 수치 보상과 비슷. 단일 에이전트. | https://arxiv.org/abs/1905.02005 [읽음, 초록] |
| N인 순위 | "Learning Ordinal Response Policies in Rank-Based Stochastic Prize-Collecting Games"(Fernando 외, 2025, v2 2026-06): 전체 순위 + 위상적 이웃 내 위치를 담은 "Ordinal Rank" 입력이 에이전트 수가 많은 게임에서 더 잘 일반화. 도메인은 그래프 라우팅. | https://arxiv.org/abs/2510.24515 [읽음, 초록] |
| 오토배틀러 종료 등수 보상 | Build, Don't Play가 "terminal utility of the placement"를 쓰지만 등수→보상 수치는 미기재. TFTMuZeroAgent는 `winloss`(등수 기반) + 전투 피해 보상, 수치 미기재. | 위 4번 표 |
| 우리 보상표 성질 | 비대칭 `[+1.0, +0.7, +0.45, +0.2, −0.35, −0.65, −1.0, −1.4]`는 합계 −1.05(균등 등수 가정 시 평균 −0.13). 대칭 LP표는 합계 0. | 직접 계산 |

**N인 순위 보상 문헌은 얕다.** 직접 대응하는 "배틀로얄/오토배틀러 등수 보상 설계 비교 연구"는 찾지 못했고, 서수 보상 일반 이론(위 3편)과 오토배틀러의 종료 등수 보상 사용례(위 2건)만 확인했다.

---

## 우리 설계와 비교

| 항목 | 실제 TFT / 선행 사례 | 우리 설계 (spec · plan 위치) | 판정 |
|---|---|---|---|
| 전투 결과 모델 | 위치·타겟·아이템·증강이 얽힌 전투. 전체 정보 ML 모델도 승패 82% 정확도. Riot은 신경망 예측으로 시뮬레이션 대체. | 보드 파워 스칼라 + BT 확률 (spec §5.5, §5.9 / plan Task 3 `win_prob`) | **근사OK** (의도적 추상화, Riot 방식과 같은 계열) |
| BT 지수 k=3, 파워 1.5배 ≈ 77% | 파워비-승률 직접 데이터 없음. 간접 근거: 전투는 강하게 결정되지만 RNG 존재(ViT 82%). 단일 스칼라는 정보가 적어 더 평탄해야 함. | `WIN_K=3.0` (spec §5.5 / plan Task 1 config, Task 3) | **근사OK** (검증 불가, 범위 k=2–4 민감도 권장) |
| 파워 합산 방식 | Lanchester 제곱 법칙은 병력 수에 초선형 이득. 별 배율 √(체력×공격력)은 이 계열과 일치(2성 √(1.8×1.5)=1.64, 3성 √(3.24×2.25)=2.70). | Σ기물 파워 × 보너스, `STAR_MULT={1:1.0,2:1.64,3:2.7}` (spec §5.3, §5.5 / plan Task 1, Task 3) | **근사OK** (기물 수 초선형 효과는 미반영, 레벨=칸 수 효과가 Σ에 들어감) |
| 패배 피해 공식 | 스테이지 기본(2/5/7/9/11/17) + 생존 적 기물당 1, 최소 1 | `STAGE_DAMAGE={…4:8,5:10,6:12,7:17}` + 1 + round(8×clip((승−패)/승, 0,1)) (spec §5.9 / plan Task 1·3 `loss_damage`) | **근사OK** (스테이지 4–6 기본값이 +1 높고 상수 +1이 더 붙음, 예: 스테이지 4 패배 피해 범위 설계 9–17 vs 위키 공식 8–16(기물 1–9기 가정)) |
| 패배 피해 의존성 | 피해가 생존 기물 수(≈ 점수차)에 비례 | 파워 차이 비례 항(0–8) | **일치** (구조 동일, 상한도 레벨 9 기준 +9와 유사) |
| 종료 등수 보상 | 오토배틀러 선례(BG, TFTMuZeroAgent)도 종료 등수 중심. Riot LP는 1–4 이득, 5–8 손실, 1등 > 2등, 8등 < 5등 (방향만 공식) | 종료 시 등수 보상, 중간 보상 없음, 비대칭표 (spec §7.3 / plan Global Constraints) | **일치** (방향) / 수치는 근거 없음(보고서에 "사용자 설명 기반" 명시) |
| 환경 규모·행동 공간 | TFTMuZeroAgent 2090행동, HS BG 245행동·판당 약 450 원자 행동·1,900 GPU시간 | 라운드당 1복합 결정 96행동, 약 50스텝/판, 총 약 10 GPU시간 (spec §7.1, §10 / plan Task 4) | **차이 큼** (의도적. 주장 범위를 "운영 의사결정 적응"으로 한정할 것) |
| 학습 상대 | BG 연구: 실제 통계 기반 보드 라이브러리(상대 보정이 최대 이득). TFTMuZeroAgent: self-play | 규칙 봇 7명 고정 로비 (spec §8 / plan Task 5 `DEFAULT_LOBBY`) | **차이 큼** (비목표로 self-play 제외했으나 상대 다양성은 필요) |
| 행동 마스크 | BG(245행동 마스크), TFTMuZeroAgent(2090 마스크), Maskable PPO 선례 | phase별 96행동 마스크 (spec §7.1 / plan Task 4) | **일치** |
| 연승/연패 골드 | 위키 TFT:Gold 현재 목록: 3–4 → +1, 5 → +2, 6+ → +3. 단 위키 패치 이력에는 10.8 "2–3(1g), 4(2g), 5+(3g)"가 있고, 14.1에서 3–4연속부터 지급으로 너프됐다는 기사, 14.8에 "2연속 1골드가 복귀했으나 공식 노트 누락"이라는 기사도 있어 **현재 값이 충돌** | 2–3 → +1, 4 → +2, 5+ → +3 (spec §5.2 / plan Task 1 `STREAK_BONUS`, Task 2 `test_streak_bonus`) | **차이 가능성 있음 / 미확인** (경제 조사 워커와 교차 확인 필요. 연패 운영이 핵심 가설이라 영향 큼) |
| XP 요구량 | 위키 TFT:Experience 표: 3:2, 4:6, 5:10, 6:20, 7:36, 8:60, 9:68(누적/구간 여부 위키가 명시 안 함) | →8:56, →9:80 (spec §5.2 / plan Task 1 `LEVEL_XP`) | **근사OK / 미확인** (경제 워커 담당, 본 조사에서는 불일치 사실만 기록) |

---

## 보완 제안

| # | 우선순위 | 제안 | 근거 | 예상 비용 | 바꿀 plan Task · 수치 |
|---|---|---|---|---|---|
| 1 | **높음** | **승리 확률 k 민감도 확인**: `WIN_K`를 {2, 3, 4}로 바꿔 `balance_check`(봇 3종 평균 등수, 경제 증강 편차, 조건별 최적 라인)를 다시 돌리고, 결과가 크게 안 변하면 보고서에 "k에 강건"이라고 쓴다. 가능하면 PPO 3시드를 k=2, 4로 1회씩 추가. | 파워비-승률 실측 근거가 없어 k=3은 정당화 불가(§1 해석). 공개 최고 모델의 승패 정확도가 82%에 머무름 → 실제 전투는 강하게 결정되되 RNG가 큼. 평가자(교수+LLM)가 "k의 근거"를 물을 수 있음. | balance_check 반복 30–45분 + (선택) 추가 학습 6회(병렬 시 약 30분 벽시계) | Task 1 `WIN_K` 외부 주입(env/lobby kwarg), Task 6 `balance_check.py --win-k`, Task 11 선택 ablation |
| 2 | **높음** | **상대 로비 다양성**: 학습 에피소드마다 봇 구성을 무작위로 뽑고(예: 7명을 4종 봇 풀에서 추출, 리롤/4코/고밸류 비율 변동), 각 봇 파워에 판당 로그정규 노이즈(σ≈0.1)를 곱한다. 평가는 기존 기본 로비 + 단일 봇 로비 유지. 최소 PPO 3시드 1세트를 "랜덤 로비 학습"으로 추가해 기본 로비 학습과 비교. | BG 연구에서 상대 라이브러리 보정이 단일 최대 개선(2.74→2.65등, 1등 20.9→27.2%). 우리의 고정 7봇은 에이전트가 특정 상대에만 과적합해 "적응"으로 보이는 행동이 사실상 로비 암기일 위험. spec §10에 이미 로비 변화 *평가*는 있으나 *학습*은 없음. | 구현 1–1.5시간 + 학습 3회(≈15분×3, 병렬) | Task 5 `Lobby`/`make_bots`에 `lobby="random"` 옵션과 봇 파워 노이즈, Task 11 `run_experiments.ps1`에 실험 추가 |
| 3 | **높음** | **연승/연패 골드표를 설정값으로 분리**하고 위키 현행값(3–4:+1, 5:+2, 6+:+3)과 현재 spec 값을 모두 돌려 본다(한쪽을 기본으로 정하되 "연패 운영" 결과가 표에 의존하는지 보고). 확정은 경제 조사 워커 결과와 교차 확인 후. | 위키 현행 목록과 패치 기사들이 서로 충돌하며 spec 값은 구 방식(10.8 시기)에 가깝다. 연패 운영이 프로젝트의 핵심 가설이라 표가 보너스 크기를 직접 정한다. | config 수정 15분 + 테스트 갱신 10분 + 비교 학습(선택) | Task 1 `STREAK_BONUS`, Task 2 `test_streak_bonus`(예: `streak_bonus(-3)==1` 등 기대값), Task 6 재검증 |
| 4 | 중간 | **보상 비교에 "합계 0으로 중심화한 비대칭표" 대조군 추가**: `REWARD_TABLES["ranker_centered"]` = ranker 각 값에서 평균(−0.13)을 뺀 표(예: 1등 ≈ +1.13, 8등 ≈ −1.27). ranker vs symmetric 비교에서 섞여 있는 "평균 이동"과 "하위권 손실이 큰 모양"의 효과를 분리. | 현재 ranker표는 합계 −1.05라 모양과 평균 이동이 섞여 있다. 보상 비교 결과 해석이 흐려질 수 있음. 등수→보상 수치는 선행 연구도 미공개라 근거는 우리 설계 논리뿐. | 표 1줄 + 학습 5시드(≈15분×5 병렬) | Task 1 `REWARD_TABLES`, Task 11 보상 비교 실험 |
| 5 | 중간 | **패배 피해 정합**: `STAGE_DAMAGE`를 위키 값(4:7, 5:9, 6:11)으로 내리고, 상수 `+1 + round(8×clip(rel))`를 "생존 기물 수 근사" `max(1, round((승자 레벨) × clip(rel, 0, 1)))`로 바꾼다. | 위키: 기본값 + 생존 적 기물당 1. 현재 식은 구조는 같지만 기본값이 1 높고 항이 하나 더 있다. 영향은 작아 우선순위 중간. | 20–30분 | Task 3 `loss_damage`(승자 레벨 인자 추가), Task 1 `STAGE_DAMAGE`, `test_loss_damage_grows_with_stage` |
| 6 | 중간 | **`docs/related_work.md` 작성**(plan File Structure에 이미 존재): 본 문서 §4·§5의 선행 사례를 "무엇을 추상화했나 / 우리와 차이"로 정리하고, 찾지 못한 것(오토체스·TFT 학술 논문)은 "찾지 못함"으로 적는다. | 핸드아웃의 "문제 정의" 25점, 설계 근거를 글로 명확히. 재현 가능한 비교 기준선이 없다는 점(TFTMuZeroAgent는 수치 없음)을 명시해야 함. | 30분(haiku 작업으로 위임 가능) | 새 Task 불필요, 기존 related_work 단계 |
| 7 | 중간 | **전투 보정 리포트**: Task 6 리포트에 (a) 판 내 파워비 구간별 실제 승률 표(설계 k의 이론값과 비교), (b) 탈락 라운드 분포와 7-6까지 가는 판 비율, (c) 로비 내 봇 파워 분산을 추가. | 실제 TFT와의 정량 비교(게임 길이, 파워비 분포)는 근거 자료를 못 찾아 못 했다(미확인) → 최소한 우리 시뮬레이터가 의도대로 동작하는지 스스로 증명. 보고서 "환경 검증" 파트에 그대로 사용. | 30분 | Task 6 `balance_check.py`, `results/balance_report.md` |
| 8 | 낮음 | **향후 과제 문구**: ① Riot식 학습된 전투 예측기로 BT 대체, ② 기물 수에 초선형인 Lanchester형 파워 집계 옵션, ③ MetaTFT 통계 기반 보정을 "보완 및 개선사항"에 기재. | 공개 승률 공식 없음, Lanchester의 TFT 적용 사례 없음(추측 아닌 "미발견"으로 기재). | 10분(문구) | 보고서 토의 파트 |

### 참고: 아직 못 한 것 · 다른 워커와 겹칠 수 있는 것
- MetaTFT/Boardle의 실제 정확도, 파워비별 승률, 판당 게임 길이(탈락 시점 분포)는 공개 자료로 확인하지 못했다. 근거 없는 수치는 넣지 않았다.
- 스트릭·XP·이자 값은 이 워커의 범위가 아니라 충돌 사실만 기록했다.

### 주요 출처 목록
- https://github.com/silverlight6/TFTMuZeroAgent (README, `markdown/full_game.md`)
- https://arxiv.org/html/2610.33845v1 — Build, Don't Play (Hearthstone Battlegrounds PPO 에이전트)
- https://www.gdcvault.com/play/1028851/Machine-Learning-Simulating-Teamfight
- https://github.com/hubkrieb/tft-round-prediction
- https://ghost.metatft.com/how-to-use-the-metatft-app
- https://wiki.leagueoflegends.com/en-us/Teamfight_Tactics_%28game%29 , https://wiki.leagueoflegends.com/en-us/TFT:Gold , https://wiki.leagueoflegends.com/en-us/TFT:Experience
- https://theglobalgaming.com/lol/how-does-damage-work-in-tft
- https://support.riotgames.com/en-us/teamfight-tactics/account/teamfight-tactics-ranked-faq
- https://arxiv.org/abs/1912.07557 , https://arxiv.org/abs/1905.02005 , https://arxiv.org/abs/2510.24515
- https://ojs.aaai.org/index.php/AIIDE/article/view/12780 (Lanchester, StarCraft)
- https://github.com/nathanielbd/ludus , https://github.com/yossielimelech/BGSimulator
