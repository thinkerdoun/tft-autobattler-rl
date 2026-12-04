# R3 조사: 기물·별 배율·시너지·운영 전략·랭크 LP

- 조사일: 2026-12-04. 현재 최신 세트는 **Set 19 "Prismatic Tour"** (패치 19.1, 2026-12-02 출시, 출처 tft.ninja/sets/19). 출시 2일째라 전략 가이드는 대부분 **Set 18 (패치 18.6)** 기준이다. 각 항목에 세트/패치를 따로 적었다.
- 방법: 공식(Riot 지원 FAQ, Riot 역할 공지, LoL 위키 Set 19 챔피언 페이지)을 우선하고, 나머지는 서드파티 가이드(tft.ninja, tftsense.gg)를 썼다. 서드파티 수치는 "(서드파티)"로 표시한다. 페이지 열람은 `web-fetch` 에이전트(WebFetch 대용)로 했고, 별도 작업 워커는 쓰지 않았다.
- **읽지 못한 출처**: Mobalytics 4개 페이지와 Blitz Set 19 페이지는 HTTP 403이라 읽지 못했다. MetaTFT·tactics.tools는 통계가 JS로 로드되어 스탯을 얻지 못했다. Riot 패치 15.4 노트는 URL을 찾지 못했다(404). 못 찾은 것은 "미확인"으로 표시했다.

---

## 조사 결과

### 1. 기물: 코스트별 수와 역할

**코스트별 기물 수 (세트 간 변동 큼)**

| 세트 | 1코 | 2코 | 3코 | 4코 | 5코 | 기타 | 합계 | 출처 |
|---|---|---|---|---|---|---|---|---|
| Set 19 (19.1) | 15 | 18 | 16 | 22 | 19 | 7코 4(전부 해금형) | 94 | https://tft.ninja/sets/19 |
| Set 18 (18.6) | 14 | 13 | 14 | 14 | 10 | - | 65 | https://tftsense.gg/study-hall/tft-champion-pool-and-odds/ (서드파티) |

- 세트마다 기물 수가 크게 다르다(Set 18 → 19에서 65 → 94). 코스트당 6개로 고정한 우리 설계와는 다르지만 의도된 추상화다.
- 기물 풀 사본 수(Set 18, 서드파티 2곳 일치): 1코 30 / 2코 25 / 3코 18 / 4코 10 / 5코 9. 출처: https://tftsense.gg/study-hall/tft-champion-pool-and-odds/, https://tft.ninja/guides/game-mechanics/champions/champion-pool. Set 19 값은 미확인.
- 코스트별 풀 총 사본(Set 18): 420 / 325 / 252 / 140 / 90 (같은 tftsense 페이지).

**역할 체계**
- Riot 공식(Set 15 / 패치 15.1, 2025-07-15): 피해 유형 **Attack / Magic / Hybrid** × 팀 역할 **Tank / Fighter / Assassin / Marksman / Caster / Specialist**의 조합으로 "18개 역할"을 말한다. 모든 세트에 18개가 다 있는 것은 아니다("not all roles will be in every set, especially Hybrids or Specialists"). 출처: https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/roles-revamped-and-item-changes/
- 역할별 효과(공식): Tank는 근접, 공격당 마나 5, 피격 마나, "더 자주 타겟됨". Fighter는 근접, 공격당 마나 10, 옴니뱀프 10%. Assassin은 근접, "덜 타겟됨". Marksman은 원거리, 평타 중심. Caster는 원거리, 공격당 마나 7과 초당 마나 2. Specialist는 고유 자원(예: Kayle은 마나 없음).
- **Set 19 현재 표기** (LoL 위키 기물 페이지의 Role 행): `Attack`/`Magic` + `Tank/Fighter/Assassin/Marksman/Caster` 형식이다. 아래 표는 내가 고른 19개(코스트당 3~5개)이며 무작위 표본이 아니다.

| 코스트 | 기물 (역할, HP/AD 1성) |
|---|---|
| 1 | Katarina(Magic Fighter, 650/30), Sett(Attack Tank, 700/45), Varus(Attack Caster, 500/35), Zoe(Magic Caster, 500/30), Elise(700/50, 역할 미조회) |
| 2 | Ashe(Attack Marksman, 550/50), Lux(Magic Caster, 550/30), Jax(Magic Fighter, 750/15), Renekton(Attack Tank, 950/50), Annie(900/50, 역할 미조회) |
| 3 | Draven(Attack Caster, 650/45), Ekko(Magic Tank, 1100/50), Syndra(Magic Caster, 650/30), Bard(650/30, 역할 미조회) |
| 4 | Jinx(Attack Marksman, 850/55), Ahri(Magic Caster, 850/30), Alistar(Magic Tank, 1400/60), Yasuo(Attack Fighter, 1100/60), Garen(1300/60, 역할 미조회) |
| 5 | Aphelios(Attack Marksman, 900/60), Akali(Attack Assassin, 1200/60), Vladimir(Magic Fighter, 1150/40), Zeri(Attack Caster, 900/60), Dr. Mundo(1300/80, 역할 미조회) |

  출처: `https://wiki.leagueoflegends.com/en-us/TFT:<이름>` (Set 19 블록). 패치 번호는 페이지에 없다.
- 관찰(위 표본 한정): 역할이 확인된 19개 중 Caster 7(Magic 4 + Attack 3), Marksman 3, Fighter 4, Tank 4, Assassin 1이다. 탱커는 **Attack Tank와 Magic Tank가 둘 다 있다**(Sett·Renekton / Ekko·Alistar). 즉 실제 TFT에서 탱커의 갈림은 "순수 vs CC"가 아니라 "피해 유형(Attack/Magic)"이다. 표본이 작아 전체 분포로 일반화하지 않는다. 전체 역할 분포 수치는 **미확인**.
- 주의: 검색 결과 요약 한 곳에 "패치 15.4가 Assassin 역할을 제거하고 Fighter를 개편했다"는 서술이 있었으나, Riot 15.4 노트는 열람하지 못해 **미확인**이다. Set 19 위키에는 Akali가 `Attack Assassin`으로 표기돼 있어 Assassin은 현재도 쓰이는 것으로 보인다. 위키 설명 한 곳에는 `Reaper`라는 라벨도 언급되지만 어떤 기물인지 확인하지 못했다.
- 역할에 따라 체력이 다르다 (위 Set 19 표본, 서드파티 가공): Tank 평균 HP 약 1040, Fighter 약 910, Caster+Marksman 약 690. 탱커는 딜러의 약 1.5배다.

### 2. 코스트가 오를 때 기본 스탯이 몇 % 강해지는가

Set 19 위키 표본(코스트당 4~6개, 위 표 + Annie·Garen·Dr. Mundo·Bard·Elise·Akali True Damage, 1성 기준, 평균은 내가 계산):

| 코스트 | n | 평균 HP | 평균 AD | 전 단계 대비 HP | 전 단계 대비 AD |
|---|---|---|---|---|---|
| 1 | 5 | 610 | 38.0 | - | - |
| 2 | 5 | 740 | 39.0 | +21% | +3% |
| 3 | 4 | 762 | 38.8 | +3% | -1% |
| 4 | 5 | 1100 | 53.0 | +44% | +37% |
| 5 | 6 | 1108 | 58.3 | +1% | +10% |

- **해석**: 기본 HP/AD는 코스트에 따라 매끄럽게 오르지 않고 역할 구성에 크게 좌우된다. 1코에서 5코까지 HP는 약 1.8배, AD는 약 1.5배다. 전투력 ∝ √(HP×AD)로 보면 약 1.65배다. 5코의 진짜 강점은 **스킬·특성 기여·5코 한 칸의 가치**이고, 원시 스탯만으로는 설명되지 않는다. 표본이 작고 역할이 섞여 있으므로 "대략 이 정도"로만 쓴다.
- spec §5.3의 "코스트가 오를수록 체력·공격력이 대략 단계마다 20~30% 높다"는 서술은 이 표본으로는 뒷받침되지 않는다(단계별 +1~44%, 비단조). 기물의 게임 내 가격이 1→5골드(5배)인 점은 상점 구조상 확실하다(코스트 = 골드 가격). 우리 `COST_POWER` 1/1.35/1.8/2.5/3.4(5코/1코 = 3.4배)는 "원시 스탯 1.65배"와 "가격 5배"의 중간값이다.

### 3. 별 배율

| 항목 | 실제 값 | 출처/세트 |
|---|---|---|
| 2성 HP / AD | ×1.8 / ×1.5 | LoL 위키 Set 19 5개 기물 모두 일치 (예: Garen HP 1300→2340→4212, AD 60→90→135), https://wiki.leagueoflegends.com/en-us/TFT:Garen |
| 3성 HP / AD | ×3.24 / ×2.25 (2성 대비 다시 ×1.8 / ×1.5) | 같음. Elise 700→1260→2268, AD 50→75→112.5 (https://wiki.leagueoflegends.com/en-us/TFT:Elise). tft.ninja도 동일 서술(서드파티): https://tft.ninja/guides/game-mechanics/champions/star-levels |
| 스킬(AP) 배율 | **미확인** (2성/3성에서 "크게 증가"라는 서술만 있음) | tft.ninja |
| 합성 사본 | 3개 → 2성, 2성 3개(총 9개) → 3성 | tft.ninja, tftsense, metabot 일치 |
| 4성 | Set 18에서 4성 존재(예: Camille AD 150/225/400/665). 랭크 11만 판 중 최종 보드에 4성이 1개 이상인 판은 0.46% | https://tftsense.gg/study-hall/tft-star-levels-explained/ (서드파티, 패치 18.4 노트 인용) |

- 우리 `STAR_MULT` 1/1.64/2.7은 √(1.8×1.5)=1.64, √(3.24×2.25)=2.70이므로 **정확히 일치**한다. 스킬 배율이 빠져 있다는 점은 한계로 적는다.
- **1~3코 3성의 특수성**: 풀이 크고(사본 30/25/18) 낮은 레벨 상점 확률이 높아 계획적으로 만들 수 있고, 이것이 리롤덱의 정의다. **4·5코 3성**은 "보통 계획이 아님", "거의 안 나옴, 억지로 만들 가치 없음"(tftsense), "주 계획이 되어선 안 됨"(tft.ninja)으로 서술된다. 사본이 10/9개뿐이라 경합에 약하다. 그래서 우리의 "4·5코는 최대 2성" 가정은 현실적이다. 1~3코 3성에 대한 추가 보너스(스킬 배율 등) 크기는 **미확인**이다.

### 4. 시너지(특성)와 상징

- **특성 수**: Set 19는 47개(공유 27 + 고유 20), Set 18은 35개(공유 25 + 단일 기물 10). 출처: https://tft.ninja/sets/19/traits, https://tftsense.gg/study-hall/tft-set-18-champions-and-traits/
- **단계(breakpoint)**: 일반 패턴은 2/4/6, 3/5/7, 2/4/6/8, 2/3/4/5, 1/2, 단일 기물 특성 1 등이고 특성마다 다르다 (https://tft.ninja/guides/game-mechanics/traits/breakpoints, 서드파티, 세트 비특정). Set 18 예: Juggernaut 2/4/6, Blossom 3/5/7/9/11, Hunter 2/3/4/5.
- **효과 크기 예** (Set 19, 패치 19.1, tft.ninja 게임 파일 파싱. 숫자 읽기는 내가 한 것이라 오차 가능):
  - Arcanist 2/4/6: AP 12/18/30% (팀), Arcanist 본인 AP 25/50/75%
  - Slayer 2/4/6: 공속 20/35/55%, 옴니뱀프 8/10/12%
  - Renegade 2/3/4/5: 치확 15/20/25/35%, 치피 12/16/20/22%
  - Hyperpop 2/3/4/5: HP 100/150/200/350, 공속 10/15/20/33%
  - Bodyguard 2/4/6: 방어력/마저 22/55/105
  - 즉 첫 단계(2)에서 스탯 +10~20%대, 마지막 단계에서 +30~55%대(스탯 종류별로 환산이 달라 "전투력 %"로 직접 환산은 불가).
- **단계 사이의 낭비**: "단계 사이에 있으면 얻는 게 거의 없다"(tftsense 상징 가이드, Set 18). 효과는 연속이 아니라 **계단식**이다.
- **상징(엠블럼)**: 정수(Spatula 또는 Frying Pan) + 기본 재료 1개로 만들고 아이템 칸 1개를 쓴다. 착용 기물이 해당 특성 +1로 계산되며 이미 그 특성이면 중복되지 않는다. 정수는 상점에서 못 사고 PvE 드랍·회전초밥·일부 증강으로 얻는다. 출처: https://tft.ninja/guides/game-mechanics/traits/emblems, https://tftsense.gg/study-hall/tft-when-to-use-emblems/ (Set 18에서 상징 20종, 레시피 있는 것 16종). Set 19 상징 목록은 **미확인**.

### 5. 운영 전략의 정의·타이밍

**공통 틀 (Set 18, 패치 18.6, tftsense 리롤 가이드)**: "모든 덱이 리롤 덱이고 롤하는 레벨만 다르다". 롤 레벨: 1코 캐리 4~5, 2코 6, 3코 7, 4코 8, 5코 9~10. 출처: https://tftsense.gg/study-hall/tft-reroll-guide/. → **우리 라인 3종(리롤/4코/고밸류)은 하나의 축(타깃 코스트 = 롤 레벨)을 3구간으로 나눈 것**이라 현실과 맞는다.

**서드파티 가이드 간 불일치**: tft.ninja 전략 페이지는 세트를 명시하지 않는다(Set 19 링크가 있어 Set 19 기준일 수도 있음). tftsense는 Set 18 패치 18.6 기준이다.

| 전략 | 정의·타이밍 | 필요 골드·체력 | 출처 |
|---|---|---|---|
| **리롤덱 (1~3코 3성)** | 1코 레벨 4~5, 2코 6, 3코 7에서 롤. **슬로우롤** = 50골드를 넘는 만큼만 롤(예: 56골드면 3번). **롤다운** = 한 번에 다 씀(바닥 0 또는 10~20 유지). 20골드 롤해서 쓸 만한 게 안 나오면 재평가. 레벨 7에선 롤다운하지 말고 슬로우롤 | 3코 2성 새로 만들기 평균 58골드(롤+구매, 풀 가득, 서드파티 계산). 3성에 필요한 골드량은 **미확인** | tftsense 리롤·롤링 가이드 (S18), tft.ninja rolling-strategy |
| **4코 2성 운영 (빠른 8)** | 3-5에 레벨 7(30골드 남기기, 지는 중이면 40), **4-1 또는 4-2에 50골드 이상 들고 레벨 8 + 롤다운**. 가난하면 4-5에 8. "4코 보드에서 롤할 돈 10골드만 남기고 8을 찍는 것은 실수". 4코 상점 확률: 레벨 7 = 10%, 레벨 8 = 30% | 레벨 7→8 XP 56 = 56골드. 4코 2성 새로 만들기 81골드, 쌍(2장) 보유 시 30골드. "골드 ≥ 남은 레벨업 골드의 1.5배"일 때 푸시 | tft.ninja when-to-level (세트 미명시), tftsense fast-8 가이드 (S18, 패치 18.2에서 XP 60→56) |
| **9레벨 고밸류 (빠른 9)** | 8까지 올리고 거의 안 롤한 채 XP를 사서 9. "건강하다면 4단계를 버리고 **5-1/5-2에 9**", 경제 증강이 있으면 4단계에 9. 9레벨 5코 확률 15%(8레벨 3%). 목표는 5코 | 레벨 8→9 XP 68(Set 18). 20골드(10롤)로 이름 지정한 5코 3종 중 1장 만날 확률 87% + 구매 5골드. 도착 시 30~40골드 보유 권장. 이름 지정 5코 1장 평균 롤 비용: 레벨 9 약 35골드 vs 레벨 8 약 153골드. 체력: 5단계 패배 1회 = 15, 6단계 = 17. "5코를 못 맞추고 낮은 체력으로 9에 오면 보드도 돈도 없다" | tftsense fast-9 가이드 (S18), tft.ninja rolling-strategy |

- 실사용 비율(탑 플레이어가 얼마나 자주 쓰는지)은 **미확인**. Set 17 패치 17.2 블로그 한 곳(https://www.dtgre.com/2026/05/tft-patch-17-2-meta-guide-reroll-vs-fast-8-set-17.html, 개인 블로그)은 "리롤이 가장 일관적, 빠른 8은 조건부, 빠른 9는 운 좋은 판에서만"이라고 서술한다.
- 레벨 타이밍 예(tft.ninja when-to-level): 레벨 4 = 2-1, 레벨 5 = 2-5(또는 무료 XP로 3-2), 레벨 6 = 3-2, 레벨 7 = 3-5.
- 기본 경제(Set 18, tft.ninja 경제 페이지 / tftsense):

| 항목 | 값 | 비고 |
|---|---|---|
| 기본 수입 | 1-2: 2, 1-3: 2, 1-4: 3, 2-1: 4, 이후 5 | tft.ninja. tftsense는 "5"만 서술 |
| 이자 | 10골드당 1, 최대 5 (50골드) | tft.ninja. tftsense는 "Riot이 일반 상한을 인쇄한 페이지를 못 찾음"이라 함. 증강으로 7까지 |
| 승리 보너스 | PvP 승리 +1 | 두 곳 일치 |
| 연승/연패 골드 | tft.ninja: 3~4연속 +1, 5연속 +2, 6+ +3. tftsense: 2~4연속 +1, 5연속 +2, 6+ +3 (Riot 14.8 노트 인용) | 2연속 보너스 여부만 **충돌**. 5연속 +2, 6+ +3은 일치 |
| 패시브 XP | 라운드당 2 (tft.ninja만, tftsense는 수치 못 찾음) | 확인된 Riot 출처 없음 |
| XP 구매 | 4골드 = 4 XP, 리롤 2골드 | 두 곳 + 인게임 버튼 |
| 레벨업 필요 XP | →3: 2, →4: 6, →5: 10, →6: 20, →7: 36, →8: 56, →9: 68, →10: 68 | tft.ninja (Set 18, 2026-11-08). 레벨 8은 패치 18.2에서 60→56, 레벨 9는 한때 64로 내렸다가 68로 복구(tftsense) |

- **상점 확률 (Set 18, tftsense, Riot 노트 14.24/17.1/16.1/13.23 인용)**, 1~5코 순, %:
  L2 100/0/0/0/0, L3 75/25/0/0/0, L4 55/30/15/0/0, L5 45/33/20/2/0, L6 30/40/25/5/0, L7 19/30/40/10/1, **L8 15/20/32/30/3, L9 10/17/25/33/15**, L10 5/10/20/40/25.
  tftsense 자신이 "Set 17 갱신 기록의 L8·L9 행이 다르다"고 적었으므로 L8/L9는 세트 간 변동이 있다.

**연패 운영 (Set 18, tftsense streaking 가이드 + tft.ninja loss-streaking, 2026-11-23)**
- 방법: 2단계에서 시작하고 **끝낼 라운드를 정해 둔** 경우에만 한다. 돈은 10→20→30→50까지 모으고 연패 동안 XP·리롤에 쓰지 않는다.
- 이득: 연패 골드(위 표) + 이자(50골드 유지) + **회전초밥 우선 선택(체력 낮은 순)**. 후자는 tft.ninja가 "가장 낮은 체력이 먼저 고른다"고 서술하며, 완전한 순서는 Riot이 공개하지 않는다.
- 비용: 패배 피해 = 스테이지 기본값 + 남은 적 기물 1개당 1. 스테이지 기본값 2단계 2, 3단계 6, 4단계 7, 5단계 10, 6단계 12 (tftsense, 14.9/16.1 노트 인용). 3단계는 2단계보다 4 더 크다. 5연패 × 적 3기물 = 2단계 25 체력, 3단계 45, 4단계 50 (같은 5연패 골드).
- 리스크: 5연패 전에 멈추면 이득이 작다(4연패 = 3골드). 보드를 팔아서 연패를 지키면 쌍도 잃는다. 롤다운이 빗나가면 체력·돈·보드가 모두 없어 "8등으로 빠르게 간다"(tft.ninja). 의도치 않은 승리로 연패가 끊기는 경우도 있다.
- 끝내는 방법/체력 하한: 리롤덱으로 전환, 또는 4-1/4-2에 8레벨 롤다운, 가난하면 4-5(더 위험). **체력 30~40 아래면 중단**(tft.ninja). 그 외 tftsense는 고정 하한을 주지 않는다.

**피벗 판단 (tft.ninja pivoting, 2026-03-31 / tftsense pivoting, S18)**
- 유효한 이유: 내 기물 사본이 풀에서 거의 소진, 다른 라인을 더 많이 들고 있음, 아이템이 다른 캐리에 훨씬 잘 맞음, 증강이 방향을 바꿈, 경합이 심함. 이유가 안 되는 것: 한 라운드 패배, 롤 한 번 빗나감, 한 명이 같은 캐리를 씀.
- 시기: 3단계 이전에 확정 금지, **3~4단계가 이상적 피벗 창**이고 늦은 피벗은 거의 실패한다(tft.ninja). tftsense: 3단계 = 라인 전체 변경도 가능(돈/체력이 받쳐주면), 4단계 = 새 2성은 약 50골드 이상 또는 쌍을 이미 들고 있을 때(약 30골드), 5단계 이후 = 이미 절반 가진 것만.
- 사본 기준: 4코 쌍 보유 상태에서 마무리하는 것이 새 2성보다 싼 한계는 풀에 2장 남았을 때까지(3번째 사본 약 102골드 vs 새 2성 약 81골드).

**상위권 유저의 체력 관리 (tftsense HP management / rolling 가이드, Set 18, 패치 18.6; 가이드 필자의 판단이며 Riot 수치 아님)**
- 핵심 규칙: "**앞으로 질 수 있는 판이 2번 정도 남았을 때 롤다운**한다". 같은 맥락에서 "다음 단계 피해 기준으로 2번 미만 버틸 체력이면 안정화".
- 안전 체력 하한 (적 기물 3~6개 기준): 3단계 18~24, 4단계 20~26, 5단계 26~32, 6단계 30~36, 7단계 40~46.
- 예: 체력 40에서 적 5기물이면 3단계 3패(각 11), 4단계 3패(각 12), 5단계 2패(15), 6단계 2패(17). 체력 20이면 3~6단계 모두 1패.
- 체력 20 미만에서는 황금 거위·큰 도박 등 일부 보상이 제안에서 빠진다(Riot 패치 18.4 노트 인용, tftsense). "20을 하한으로 삼지 마라".
- 체력을 소모해도 되는 경우: 싸게 질 수 있는 2단계, 연승 중이 아닐 때, 쓸 라운드를 정해 둘 수 있을 때.
- 상위 유저의 평균 등수·순방률 목표치는 **미확인**.

### 6. 랭크 LP

| 항목 | 내용 | 출처 |
|---|---|---|
| **공식 규칙** | "4등 이상으로 끝내면 LP를 잃지 않고, 5등 이하로 끝내면 LP를 얻지 않는다." LP는 "얼마나 잘했는지"에 따라 증감한다. 공식 LP 표(순위별 수치)는 **없음** | Riot 랭크 FAQ (2026-03-10 기준) https://support.riotgames.com/en-us/tft/account/teamfight-tactics-ranked-faq |
| 순위별 LP 대략치 | 1등 +35~45, 2등 +25~35, 3등 +15~25, 4등 +5~15, 5등 -5~-15, 6등 -15~-25, 7등 -25~-35, 8등 -35~-50. 사이트 스스로 "정확한 값은 다름"이라 표기 | https://tft.ninja/guides/ranked/tiers-and-lp (2026-10-06 갱신, 서드파티 추정) |
| 대칭 여부 | 위 범위는 4/5등을 기준으로 **대칭에 가깝고**(4등 +5~15 ↔ 5등 -5~-15 등) **8등만 양의 짝이 없다**(-35~-50 vs 1등 +35~45는 중점 기준으로 1등 +40, 8등 -42.5로 비슷). 사이트가 대칭 규칙을 명시한 것은 아니다 | 같음 |
| 추정치 충돌 | 검색 중 다른 서드파티는 1등 +60~90, 8등 -70~-90 등 훨씬 큰 값을 제시했다. **출처 간 합의 없음** | 검색 결과 요약 (원문 미열람) |
| MMR 영향 | Riot은 MMR 수치·공식·LP 표를 공개하지 않는다(tftsense, 2026-11-05 갱신). tft.ninja는 로비 평균 MMR이 내 MMR보다 높으면 "이길 때 더 얻고 질 때 덜 잃는다"고 서술하나 Riot FAQ에는 이 내용이 없다 → **미확인**. FAQ에서 MMR이 언급되는 곳은 시즌 소프트 리셋, 서버 이전, 강등 조건뿐 | https://tftsense.gg/study-hall/tft-mmr-explained/ , Riot FAQ |
| 배치고사 | 5판, 판당 최대 100 LP, LP 손실 없음, Iron II에서 시작 | Riot FAQ |
| 승급/강등 | 100 LP에서 자동 승급(승급전 없음). 마스터 이상만 LP 감소(Master 50, GM 150, Challenger 250, 14판 비축 후) | Riot FAQ |
| **순방** | "순방"이라는 단어는 웹 출처 어디에서도 정의를 찾지 못했다(**미확인**). 서구 가이드는 "top-4 rate"와 "평균 등수"를 개인 지표로 권한다(tftsense MMR 가이드). 한국 커뮤니티의 "순방"(순위 방어, 4등 이내로 LP 하락을 막는 것)은 사용자 설명(spec §1)과 일치하며, 위 Riot 규칙(4등 이상은 LP를 잃지 않는다)이 그 근거가 된다 | Riot FAQ, tftsense |

### 7. 체력 모델 참고: 패배 피해

- 위 연패 항목 값(스테이지 기본값 2/6/7/10/12 + 남은 적 기물 수)과 상위권 체력 하한 표는 모두 **Set 18 서드파티(tftsense) 출처**다. 7단계 기본 피해는 **미확인**.

---

## 우리 설계와 비교

위치 표기: spec = `docs/superpowers/specs/2026-12-04-tft-autobattler-rl-design.md`, plan = `docs/superpowers/plans/2026-12-04-tft-autobattler-rl.md`.

| 항목 | 실제 TFT | 우리 설계 (위치) | 판정 |
|---|---|---|---|
| 코스트별 기물 수 | Set 19: 15/18/16/22/19 (+7코 4), Set 18: 14/13/14/14/10 | 코스트당 6, 총 30 (spec §5.3, plan Task 1) | 근사OK (의도된 추상화) |
| 상점 슬롯에서 특정 기물이 나올 확률 | 코스트 확률 ÷ 그 코스트 기물 수 (Set 18 기준 1/13~1/14, 5코 1/10) | 코스트 확률 ÷ 6 (plan Task 2 `roll_shop`: 코스트별 6개 중 잔량 비례) | **차이 큼**: 같은 골드로 타깃을 약 2.2배(2코 6 vs 13) 빨리 찾음. 리롤 라인이 과대 평가됨 |
| 풀 사본 수 | 30/25/18/10/9 | `POOL_SIZE` 동일 (plan Task 1) | 일치 |
| 상점 확률 L2~L7 | Set 18과 동일 값 | `SHOP_ODDS` 동일 (plan Task 1) | 일치 |
| 상점 확률 L8 | 15/20/32/**30**/3 | 18/25/32/**22**/3 | **차이 큼** (4코 22% vs 30%: 4코 라인 비용 과대) |
| 상점 확률 L9 | 10/17/25/33/**15** | 10/20/25/35/**10** | **차이 큼** (5코 10% vs 15%: 고밸류 라인 과소 평가) |
| 최대 레벨 | 10 (L10 = 5코 25%) | 9 (spec §5.2) | 근사OK (9레벨 고밸류를 정의로 삼았으므로 의도적) |
| 레벨 8→9 XP | 68 (Set 18) | 80 (spec §5.2, plan Task 1 `LEVEL_XP[8]=80`) | **차이 큼** (고밸류 라인 12골드 더 비쌈). 레벨 3~8 필요 XP는 일치(2/6/10/20/36/56) |
| 연승/연패 골드 | 2~4연속 +1, 5연속 +2, 6+ +3 (2연속 여부만 출처 충돌) | 2~3연속 +1, **4연속 +2, 5+ +3** (`STREAK_BONUS`, spec §5.2, plan Task 1) | **차이 큼**: 우리 연패/연승이 한 단계 빨리 보상받음. 연패 운영의 이득이 과대 |
| 이자·기본 수입·승리 골드·XP 구매·리롤 | 이자 10당 1(상한 5), 수입 5(1단계 2/2/3, 2-1은 4), 승리 +1, 4골드=4XP, 리롤 2 | spec §5.2, plan Task 1 | 일치 (2-1 수입 4 vs 5는 근사OK) |
| 역할 체계 | Attack/Magic(/Hybrid) × Tank/Fighter/Assassin/Marksman/Caster(/Specialist). 탱커도 Attack/Magic으로 갈림 | 6역할: AD·AP 딜러, AD·AP 브루저, 순수 탱커, CC 탱커 (spec §5.3) | 근사OK. 탱커 2종은 우리 고유 분류(실제는 Attack/Magic). 사용자 결정이며 CC 탱커 효과가 아이템 궁합을 늘리므로 유지 |
| 코스트당 역할 분포 | 표본상 딜러(Caster+Marksman)가 과반, 탱커·파이터 각 약 20%. 전수 분포 미확인 | 코스트당 딜러 2/브루저 2/탱커 2 균등 | 근사OK |
| 코스트별 기본 스탯 | HP 610→740→762→1100→1108, AD 38→39→39→53→58 (Set 19 표본, 5코/1코 ≈ 1.8×HP, 1.5×AD, ≈1.65 전투력) | `COST_POWER` 1/1.35/1.8/2.5/3.4 (spec §5.3, plan Task 1). 근거 문장: "단계마다 20~30%" | **차이 큼** (근거 문장이 표본과 안 맞음). 수치 자체는 가격(5배)과 스탯(1.65배)의 중간이라 쓸 수 있음 |
| 별 배율 (HP/AD) | 2성 ×1.8/×1.5, 3성 ×3.24/×2.25 | `STAR_MULT` 1/1.64/2.7 = √(HP×AD) (spec §5.3) | 일치 (스킬 배율 미확인) |
| 합성 사본 수 | 3 / 9 | `star_of`: 1~2→1성, ≥3→2성, ≥9→3성 (plan Task 1) | 일치 |
| 1~3코 3성 특수성 | 계획적으로 만드는 주력 | ×1.3 보너스 (`REROLL_3STAR_BONUS`) | 근사OK (실제 보너스 크기 미확인) |
| 4·5코 3성 | "거의 안 나옴"(4성은 Set 18에 존재하나 0.46%) | 최대 2성 | 일치 |
| 시너지 | 2/4/6 등 **계단식**, 단계 사이는 거의 무효. 특성 35~47개 | 연속식 `min(0.30, 0.05×(타깃 기물 수+2×상징))` (plan Task 3) | 근사OK (계단 vs 연속 차이는 작은 영향) |
| 상징 | 정수+재료로 제작, 해당 특성 **+1** | 증강 "상징": 라인 파워 +15%, 시너지 계산에서 2기물분 (spec §5.6, plan Task 3) | 근사OK (제작 아이템이 아닌 증강으로 단순화) |
| 리롤덱 정의 | 1코 L4~5, 2코 L6, 3코 L7에서 롤, 슬로우롤 = 50 초과분 | 리롤 라인 L5~7, `ROLL_FLOORS=[None,50,20,0]` (spec §5.4, plan Task 2) | 일치 |
| 리롤 타깃 사본 | 캐리 1개 3성 위주(근거 수치 **미확인**) | 2개 기물 × 9사본 (`LINE_TARGETS[0]`, plan Task 2) | 미확인 (실제 목표 사본 구성을 확인하지 못함) |
| 4코 2성 운영(빠른 8) | 4-1/4-2에 50골드+ 들고 8 + 롤다운, 쌍 있으면 30골드면 충분 | 4코봇: 4-1에 8 후 20까지 리롤 (spec §8, plan Task 5) | 일치 |
| 9레벨 고밸류(빠른 9) | 5-1/5-2에 9, XP 68 + 롤 20골드+, 5코 15% | 5-1 이후 9 도달 시 0까지 롤 (spec §8) | 근사OK (XP·확률 수치는 위 항목) |
| 연패 운영 | 2단계에서 시작, 끝낼 라운드를 정함, 체력 30~40이면 중단, 회전초밥 낮은 체력 우선 | `loss_mode` 보드 ×0.5, 회전초밥 체력 오름차순 선택 (spec §5.8, plan Task 3/5) | 근사OK (회전초밥 우선권 일치. ×0.5면 같은 파워 상대에게 승률 약 11%라 "실수로 이김"도 재현됨) |
| 피벗 | 3~4단계가 창, 5단계 이후는 절반 가진 것만. 이유 = 사본 소진/경합/아이템/증강 | 매 라운드 피벗 가능, 비용은 판매 환급+리롤 골드 손실 (plan "빌더 재량" 문단, Task 2) | 근사OK (비용이 자연히 후반 피벗을 막음) |
| 체력 관리 기준 | "질 수 있는 판 2번 남았을 때 롤다운", 스테이지별 안전 하한 | 봇: 체력 ≤ 30이면 20까지 리롤 (plan Task 5) | 근사OK (고정 30 vs 스테이지 가변) |
| 패배 피해 | 스테이지 기본 2/6/7/10/12 + 남은 적 기물 수 | `STAGE_DAMAGE` {2:2,3:5,4:8,5:10,6:12,7:17} + 1 + round(8×파워 차) (plan Task 1/3) | 근사OK (3·4단계 ±1, 5·6단계 일치) |
| LP 부호 | 4등 이상 LP 손실 없음, 5등 이하 LP 획득 없음 | 두 보상표 모두 4등까지 +, 5등부터 − (spec §7.3) | 일치 |
| LP 크기 | 순위별 중점 +40/+30/+20/+10/-10/-20/-30/-42.5 (서드파티, 불확실) | ranker `[+1,+.7,+.45,+.2,-.35,-.65,-1,-1.4]`, symmetric `[+1,+.71,+.43,+.14,-.14,-.43,-.71,-1]` | 근사OK (정규화 시 서드파티 중점은 1/.75/.5/.25/-.25/-.5/-.75/-1.06으로 symmetric에 더 가깝고, ranker는 5~8등이 약 1.3~1.4배 가혹. 비대칭성은 사용자 관찰에 근거하며 웹 출처로 확인되지 않음) |
| MMR | 크기에 영향(서드파티 주장, 미확인) | 고정 표 (MMR 없음) | 근사OK (의도된 단순화) |
| 순방 | 4등 이내 (Riot 규칙과 일치, 용어 정의는 웹 미확인) | `top4_rate` 지표, 7·8등 회피 목표 (spec §1, §10) | 일치 |

---

## 보완 제안

최대 8개. 소요 시간은 구현+테스트 기준 추정이다.

| # | 우선순위 | 제안 | 근거 | 예상 비용 | 바꿀 곳 |
|---|---|---|---|---|---|
| 1 | **높음** | **L8/L9 상점 확률과 8→9 XP를 실제 값으로 맞춘다.** L8 `[.15,.20,.32,.30,.03]`, L9 `[.10,.17,.25,.33,.15]`, `LEVEL_XP[8]=68` | 실제(Set 18, Riot 16.1 노트 인용)와 4코 8pp, 5코 5pp 차이. 4코 라인과 고밸류 라인의 비용이 직접 틀어져 Task 6 밸런스가 왜곡된다. 값만 바꾸면 되고 구조 변경 없음. 세트 간 변동이 있으므로 보고서에 "Set 18 기준"이라고 명시 | 15분 | plan Task 1 `config.py`의 `SHOP_ODDS[8]`, `SHOP_ODDS[9]`, `LEVEL_XP[8]`; spec §5.2 레벨 필요 XP 문구(→9: 80 → 68). `tests/test_augments.py`의 확률 합 테스트는 그대로 통과 |
| 2 | **높음** | **연승/연패 골드 표를 실제로 맞춘다.** `STREAK_BONUS`: 2~4연속 +1, 5연속 +2, 6+ +3 (2연속 보너스는 tftsense가 인용한 Riot 14.8 노트를 따라 유지) | 우리는 4연속 +2, 5+ +3이라 연패 이득이 한 단계 빠르고 큼. 이 값이 "연패 운영 사용 빈도"와 "7·8등 회피"의 핵심 실험 결과를 좌우하므로 현실 값으로 맞춰야 해석이 방어된다. 2연속 보너스 여부는 출처가 충돌하므로 보고서에 한 줄 기록 | 10분 | plan Task 1 `STREAK_BONUS`; Task 2 `test_streak_bonus`의 기대값 (`streak_bonus(4)==2`→1, 새 값 `streak_bonus(5)==2`, `(-7)==3` 유지); spec §5.2 연승/연패 문구 |
| 3 | **높음** | **상점 희석(필러 슬롯) 추가.** `roll_shop`에서 코스트 c의 슬롯이 우리 6개 기물이 아닌 "비모델 기물"일 확률 `1 - 6/N_DISTINCT[c]`로 슬롯을 -1(빈칸) 처리한다. `N_DISTINCT={1:14,2:13,3:14,4:14,5:10}` (Set 18) | 현재 설계는 특정 기물의 슬롯당 확률이 실제의 약 2.2배(2코)~1.7배(5코)다. 리롤덱은 "타깃을 얼마나 빨리 찾는가"가 비용의 핵심이라 이 차이가 라인 간 밸런스를 가장 크게 흔든다. 풀 구조·행동 공간은 안 바뀌고 `roll_shop` 안 10줄 수준. 5코는 1/10이라 코스트별로 희석 정도가 다르다는 점도 반영됨 | 30분 + Task 6 재튜닝 | plan Task 1 `config.py`에 `N_DISTINCT`; Task 2 `UnitPool.roll_shop`; 테스트 추가 (`test_shop_dilution`: 2코 L6에서 특정 기물 슬롯 확률 ≈ 0.40/13). 풀 보존 테스트는 영향 없음 |
| 4 | 중간 | **코스트 파워의 근거 문장을 수정한다** (수치는 유지). "단계마다 20~30% 강해진다" 대신 "실제 TFT는 코스트 1→5에서 원시 HP·AD가 약 1.8×·1.5×(전투력 ≈1.65×, Set 19 표본)이지만 가격은 5배이고 스킬·특성 기여가 크다. `COST_POWER` 3.4배는 둘의 중간값으로 Task 6에서 보정했다"고 쓴다 | 평가자(교수+LLM)가 수치 근거를 물을 수 있다. 현재 문장은 Set 19 표본과 어긋나 반박 가능. 표 §2를 그림 한 장으로 보고서에 넣을 수 있음 | 15분 (문서만) | spec §5.3 "기물 파워" 문단; plan Task 13 `docs/related_work.md`의 수치 근거 항목; 최종 PPT 환경 슬라이드 |
| 5 | 중간 | **봇의 체력 규칙을 "남은 패배 가능 횟수" 기준으로 바꾸고, 같은 값을 관측에 추가한다.** 규칙 = `hp ≤ 2 × (STAGE_DAMAGE[다음 스테이지] + 5)`이면 현재 라인의 롤 바닥을 20(또는 0)으로 낮춤, 연패 중이면 중단. 관측에 `survivable_losses = hp / (STAGE_DAMAGE[stage]+5)` 추가 | 실제 상위권 기준은 "질 수 있는 판 2번"이며 고정 체력 30이 아니다. 봇이 기준선이므로 봇 현실성이 곧 "RL이 사람 규칙보다 나은가" 비교의 타당성이다. 에이전트에게도 같은 파생 특성을 주면 네트워크가 단계별 체력 가치를 학습하기 쉽다 | 40분 | plan Task 5 `bots.py` 공통 규칙(체력 ≤ 30 안정화 문구), `encode_obs`(OBS_DIM +1), `test_env.py` 관측 차원 |
| 6 | 중간 | **봇 레벨 타임라인을 실제 가이드와 대조하는 항목을 `balance_check.py`에 추가한다.** 라운드별 평균 레벨을 기준값(레벨 4 @2-1, 5 @2-5~3-2, 6 @3-2, 7 @3-5, 8 @4-1/4-2 (50골드+), 9 @5-1/5-2)과 함께 `balance_report.md`에 표로 낸다 | 라인 3종 정의가 현실과 맞는지 보고서에서 한 표로 방어할 수 있다. 어긋나면 봇 규칙(plan Task 5)이나 `LEVEL_XP`가 잘못된 것이므로 버그 탐지에도 쓰임. 이후 Task 12 `fig_level_timeline.png`와 같은 형식으로 재사용 | 25분 | plan Task 6 `balance_check.py` (이벤트 로그의 `level`이 이미 있음) |
| 7 | 낮음 | **시너지를 계단식으로 바꾸고 상징을 +1 카운트로 맞춘다.** 계단 값 예: 타깃 기물 수 2/4/6 → +8%/+18%/+30%, 단계 사이는 이전 값 유지. 상징은 `2×상징`이 아니라 `+1` | 실제는 계단식("단계 사이는 거의 무효")이며 효과 크기도 0~30%대로 우리 상한과 맞다. 계단식이면 "2/4/6 단계에 맞춰 기물 수를 맞추는" 레벨·보드 결정이 생겨 현실감이 오르지만 영향이 작고 Task 6 재튜닝이 필요하다 | 25분 + 재튜닝 | plan Task 3 `board_power` 시너지 식; spec §5.5 시너지 보너스 문단 |
| 8 | 낮음 | **LP 민감도 보상표 추가와 연패 종료 지표 기록.** (a) `REWARD_TABLES["community"] = [1, .75, .5, .25, -.25, -.5, -.75, -1.06]` (tft.ninja 중점 정규화)을 정의만 해 두고 시간이 남으면 시드 3개로 비교. (b) `evaluate.py`에 연패 종료 시점 체력(`hp_at_streak_end`)을 열로 추가해 "실제 가이드의 중단 체력 30~40"과 비교 | Riot은 LP 표를 공개하지 않고 서드파티 추정이 충돌한다. 보상 설계가 사용자 관찰에 근거한 선택임을 정당화하려면 서드파티 중점을 제3의 기준으로 보여주는 것이 방어에 유리하다. (b)는 "망한 판 6등 사수" 행동 분석에 쓸 수 있는 현실 기준을 준다 | (a) 5분 + 선택 학습 3회, (b) 20분 | plan Task 1 `REWARD_TABLES`, Task 10 `evaluate.py` 열, Task 11 hp-extra 그룹에 선택 추가 |

**적용 순서 권장**: 1, 2, 3은 Task 1~2 구현 때 함께 반영한다(Task 6 밸런스 튜닝 전에). 4는 보고서 작성 시 반영해도 된다. 5, 6은 Task 5·6에 포함하되 12/5 게이트 시간이 모자라면 5부터 버린다. 7, 8은 12/7 이전 여유가 있을 때만 한다.

**한계**
- 서드파티 수치는 세트·패치에 따라 바뀐다. 상점 확률 L8/L9와 8→9 XP는 Set 18 값이며 Set 19 값은 확인하지 못했다.
- Set 19 기물 스탯은 코스트당 4~6개 표본이라 평균이 불안정하다.
- 스킬 배율, 3성 특수 보너스, 탑 플레이어의 사용 비율은 확인하지 못했다.
- MMR이 LP 크기에 미치는 영향은 공식 출처로 확인하지 못했다.

## 출처 목록

공식(Riot): Riot 랭크 FAQ https://support.riotgames.com/en-us/tft/account/teamfight-tactics-ranked-faq (2026-03-10), Riot 역할 공지 https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/roles-revamped-and-item-changes/ (Set 15, 2025-07-15), LoL 위키 Set 19 챔피언 페이지 `https://wiki.leagueoflegends.com/en-us/TFT:<이름>` (Elise, Annie, Bard, Garen, Dr._Mundo 외 20여 개).

서드파티: https://tft.ninja/sets/19, https://tft.ninja/sets/19/traits, https://tft.ninja/guides/ranked/tiers-and-lp, https://tft.ninja/guides/game-mechanics/champions/star-levels, https://tft.ninja/guides/game-mechanics/champions/champion-pool, https://tft.ninja/guides/game-mechanics/economy, https://tft.ninja/guides/game-mechanics/leveling, https://tft.ninja/guides/game-mechanics/traits/overview, https://tft.ninja/guides/game-mechanics/traits/breakpoints, https://tft.ninja/guides/game-mechanics/traits/emblems, https://tft.ninja/guides/strategy/loss-streaking, https://tft.ninja/guides/strategy/rolling-strategy, https://tft.ninja/guides/strategy/when-to-level, https://tft.ninja/guides/strategy/pivoting, https://tftsense.gg/study-hall/tft-champion-pool-and-odds/, https://tftsense.gg/study-hall/tft-star-levels-explained/, https://tftsense.gg/study-hall/tft-rolling-guide/, https://tftsense.gg/study-hall/tft-reroll-guide/, https://tftsense.gg/study-hall/tft-fast-8-guide/, https://tftsense.gg/study-hall/tft-fast-9-guide/, https://tftsense.gg/study-hall/tft-streaking-guide/, https://tftsense.gg/study-hall/tft-pivoting-guide/, https://tftsense.gg/study-hall/tft-hp-management/, https://tftsense.gg/study-hall/tft-tempo-vs-economy/, https://tftsense.gg/study-hall/tft-mmr-explained/, https://tftsense.gg/study-hall/tft-when-to-use-emblems/, https://tftsense.gg/study-hall/tft-set-18-champions-and-traits/, https://metabot.gg/en/TFT/guides/tft-star-levels-champion-pool-explained (HP·AD 배율에서는 다른 출처와 충돌하여 쓰지 않음), https://www.dtgre.com/2026/05/tft-patch-17-2-meta-guide-reroll-vs-fast-8-set-17.html (Set 17, 개인 블로그, 정성적 서술만 인용).
