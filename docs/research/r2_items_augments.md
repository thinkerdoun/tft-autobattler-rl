# R2 조사: 아이템 · 증강 · 회전초밥(캐러셀)

- 작성일: 2026-12-04 / 담당: 조사 워커 R2 / 대상 설계: `docs/superpowers/specs/2026-12-04-tft-autobattler-rl-design.md`, `docs/superpowers/plans/2026-12-04-tft-autobattler-rl.md`
- **기준 시점**: 최신 세트는 **Set 19 "Prismatic Tour"** (패치 19.1, Riot 공지 시각 2026-12-01). 직전 세트는 Set 18 "Enchanted Wilds"(18.1 = 2026-08-25), Set 17 "Space Gods"(17.1 = 2026-04-14). Set 19는 출시 3일째라 **Riot 공식 문서에 있는 것은 패치 노트뿐**이고, 세트 전용 수치(증강 등급 확률, PvE 드랍 기대값 등)는 대부분 아직 공개되지 않았다.
- **출처 신뢰도 표기**: 【공식】Riot 패치노트/공식 글, 【커뮤니티】tactics.tools · metabot.gg · senseos.gg · turbosmurfs.gg · op.gg 등 서드파티. 서드파티는 Riot 노트를 인용해 정리한 것이 많아서, 가능한 한 원 출처(Riot 노트)를 같이 적었다. 확인하지 못한 것은 **미확인**으로 표시한다.
- 조사 방법: Riot 공식 패치노트 페이지(13.12, 14.5, 17.1, 17.2, 18.1, 18.6, 19.1)와 Roles Revamped 글을 직접 내려받아 읽었고, 서드파티 페이지는 같은 방식으로 본문을 읽었다. op.gg·Mobalytics 증강 통계 표는 JS 렌더링/차단(403)으로 **수치를 수집하지 못했다**.

---

## 조사 결과

### 1. 아이템 재료 · 완성템 체계

| 항목 | 실제 TFT | 출처 / 세트·패치 |
|---|---|---|
| 재료(컴포넌트) 종류 | 기본 재료 8종: B.F. 소드(AD), 곡궁(공속), 쓸데없이 큰 지팡이(AP), 여신의 눈물(마나), 쇠사슬 조끼(방어), 음전자 망토(마저), 거인의 허리띠(체력), 연습용 장갑(치명/회피). 여기에 **스패출러**(엠블렘·특수템용)가 더해져 "9종"으로 세는 곳이 많다. Set 17/18에는 **프라잉팬**도 있었다(치트시트 표에 Frying Pan 행). Set 19에서 프라잉팬 존재 여부는 **미확인**. 재료 개수 표기가 출처마다 다르다(metabot: Set 18 "11종/65개 아이템", 같은 페이지 표는 10종) → 8종 + 특수 재료 1~2종으로 이해하면 된다. | 【커뮤니티】https://metabot.gg/en/TFT/guides/tft-items-components-recipes-how-to-combine (9종, Set 19 시점), https://metabot.gg/en/TFT/18/items/cheat-sheet (Set 18 표) |
| 조합 규칙 | 재료 2개 → 완성템 1개, **순서 무관, 같은 재료 2개도 가능**. 8종끼리 쌍 36가지 = 일반 완성템 36종(Set 19 목록에서 36종 확인: Adaptive Helm, Archangel's Staff, Bloodthirster, Blue Buff, Bramble Vest, Crownguard, Deathblade, Dragon's Claw, Edge of Night, Evenshroud, Gargoyle Stoneplate, Giant Slayer, Guinsoo's Rageblade, Hand of Justice, Hextech Gunblade, Infinity Edge, Ionic Spark, Jeweled Gauntlet, Kraken's Fury, Last Whisper, Morellonomicon, Nashor's Tooth, Protector's Vow, Quicksilver, Rabadon's Deathcap, Red Buff, Spear of Shojin, Spirit Visage, Steadfast Heart, Sterak's Gage, Striker's Flail, Sunfire Cape, Thief's Gloves, Titan's Resolve, Void Staff, Warmog's Armor). 스패출러 조합 = 엠블렘/특수템, 그 위에 Radiant(상위 등급)·Artifact(유닛 전용) 계층이 있다. | 【커뮤니티】https://tactics.tools/info/items (Set 19 목록) |
| 기물당 보유 한도 | 완성템 **3개** | 【커뮤니티】metabot 가이드 위 URL. 설계(MAX_ITEMS_PER_UNIT=3)와 동일 |
| 되돌릴 수 있는가 | 기본적으로 **합치면 못 되돌린다**. 되돌림/교체 수단은 소모품으로 따로 지급된다(아래 "도구" 행). | 【커뮤니티】metabot 가이드("Commit — you can't un-combine"), 【공식】14.5 노트 |
| 역할 분류 | **Riot은 아이템 자체에 "AD딜/AP딜/탱" 공식 분류를 두지 않는다.** 공식 체계는 **기물 쪽 역할**이다. Set 15(K.O. Coliseum) "Roles Revamped"에서 역할 = **피해 유형(Attack / Magic / Hybrid) × 팀 역할(Tank / Fighter / Assassin / Marksman / Caster / Specialist)** 으로 재정의, 조합하면 최대 18개 역할. 역할은 "아이템 추천"과 마나 획득 방식을 정한다. "서포터"는 팀 역할에 없다. 아이템은 구성 재료의 스탯으로 사실상 분류된다(아래). | 【공식】https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/roles-revamped-and-item-changes/ (Set 15) |
| Set 15 아이템 변경 | ① 마나(Mana) 스탯 → **마나 재생(Mana Regen)** 으로 대부분 교체(Tear, Shojin, Archangel's, Hand of Justice 등). ② 재료로 만든 완성템은 **더 이상 Unique가 아님**(같은 아이템 중복 장착 가능). ③ "체력 구간에서 1회 발동" 효과를 **Lifeline** 으로 통일. ④ Blue Buff 재작업(눈물 2개 = "마나 생성 템", AD/AP 15 + 마나재생 5), Adaptive Helm은 역할별 보너스(탱/파이터: 방어·마저, 그 외: AD/AP), Giant Slayer는 탱커 상대 추가 피해, Edge of Night는 Unique 해제 등. | 같은 공식 글 |
| 최신(Set 19, 19.1) 아이템 | 코어 아이템 재작업: Bloodthirster(옴니뱀프 증가), Blue Buff(마나 중심), Crownguard, Rabadon's Deathcap·Deathblade(모든 출처의 AP/AD 증폭), Titan's Resolve(체력 기반, **곡궁으로 만드는 방어템**). | 【공식】https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-19-1/ |
| 완성템 역할 성격(연구자 정리) | 구성 재료로 보면 **AD+AD/곡궁/장갑 → 물리 딜**(Deathblade, Giant Slayer, Infinity Edge, Last Whisper, Red Buff, Thief's Gloves 계열), **AP+AP/눈물 → 마법 딜**(Rabadon's, Archangel's, Blue Buff, Void Staff 계열), **AD+방어 → 브루저**(Edge of Night, Titan's Resolve, Bloodthirster, Kraken's Fury, Sterak's 계열), **AP+방어/체력 → AP 파이터·유틸**(Crownguard, Ionic Spark, Morellonomicon, Nashor's), **방어+방어 → 탱**(Bramble, Dragon's Claw, Gargoyle, Sunfire, Warmog, Evenshroud). 이 분류는 **공식이 아니라 재료 구성 기준의 정리**이며, 개별 조합의 정확한 레시피 쌍은 Set 18 치트시트 표를 읽어 대조했지만 쌍마다 일일이 재검증하지는 않았다(**부분 미검증**). | metabot Set 18 치트시트 + tactics.tools Set 19 효과 텍스트 + 19.1 노트에서 종합 |
| 재조합/분해 도구 | **존재함**: Item Remover(회색 오브에서 지급 예시), Magnetic Remover·Golden Item Remover(증강 보상으로 지급), **Reforger**(17.2 노트 문맥상 엠블렘/아이템을 다른 것으로 재굴림하는 용도), **Component Anvil**(재료 중 선택, 증강 문구 기준 "4개 중 선택"), Completed Item Anvil, Artifact Anvil, Masterwork Upgrade(Radiant 업그레이드, 14.5). 모두 **희소 소모품**이고 기본 경제에선 구할 수 없다. 각 도구가 반환하는 정확한 결과(분해 시 재료로 돌아오는지 등)는 **미확인**. | 【공식】https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-14-5-notes/ (Set 10), https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-17-2/ ; 【커뮤니티】https://tactics.tools/info/augments |

### 2. 한 판에서 얻는 재료·완성템의 개수와 출처

| 항목 | 실제 TFT | 출처 / 세트·패치 |
|---|---|---|
| 한 판 평균 재료·완성템 총개수 | **미확인.** 공식·서드파티 어디에서도 "한 판에 얻는 재료 N개" 같은 기대값 통계를 찾지 못했다. Riot이 공개한 것은 구조뿐이다. | — |
| 출처 종류 | 캐러셀(기물+장착 아이템 선택), PvE 라운드 루팅, 증강 보상, 오프닝 인카운터(시작 시 앤빌 지급 등), 신 세트 고유 메커닉(Set 17 신의 제단, Set 18 위습 등). 연패/하위 체력 보정은 세트마다 다르다(아래). | 【공식】17.1, 18.1, 19.1 노트 |
| PvE 라운드 구성 | 스테이지 1은 오프닝(1-1) + PvE 1-2·1-3·1-4. 이후 스테이지마다 **x-7이 PvE**: 2-7 Krugs, 3-7 Wolves, 4-7 Raptors, 5-7 Drake, 6-7 이후 Herald(Set 18 라운드 리스트 기준). 평균 게임 길이는 마지막 라운드 평균 **31.4 ≈ 5-6**(Set 18 랭크 140,795판, Gold~Challenger). | 【커뮤니티】https://senseos.gg/guides/tft/rounds-and-stages/ (게임 파일 + DataSense 집계) |
| 루팅 규칙(오브) | 14.5부터 **같은 PvE 라운드에서 모든 플레이어가 같은 등급·같은 개수의 오브**를 얻는다(내용물은 다르고 가치는 같음). 등급 4단계 회색<파랑<금<프리즘. **스테이지 1에는 금/프리즘 오브 없음.** 예시: 초반 회색 = 골드 2 + 아이템 리무버, 후반 금 = 5코스트 + 골드 13. | 【공식】14.5 노트(Set 10) https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-14-5-notes/ |
| 놓친 루팅 | 18.1부터 4-7 이후 PvE에서 못 잡은 루팅은 **다음 PvE로 이월**. | 【공식】18.1 노트 https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-18-1 |
| 스테이지 1 PvE 변화 | 19.1에서 "재료 1개만 주는 오프닝" 제거(스테이지 1 미니언). 17.2에서 스테이지 1~3 평균 루팅 소폭 감소(경제 인플레 축소 목적). | 【공식】19.1, 17.2 노트 |
| 스테이지별 PvE 드랍 **기대값** | **미확인(비공개)**. 2019년 Riot 디자이너 설명(Set 1 시절: 1-2~1-4는 아이템/골드 랜덤, 이후 Krugs/Wolves/Raptors는 "아이템 1개 이상 또는 5골드 보장", 아이템 총량 상한 RNG 보호)이 남아 있으나 **오래돼서 현재 규칙으로 쓰지 않는다.** | 【커뮤니티·구버전】https://www.esportstales.com/teamfighttactics/item-and-gold-drop-rate-by-pve-round (2019) |
| 연패/하위 체력 보정 | **Set 17에서만 확인**: 체력 하위 플레이어는 신의 제단에서 더 높은 코스트 기물을 받고 PvE에서 랜덤 재료 대신 **Component Anvil**(재료 선택)을 받음. 17.2에서 "하위권에 컴포넌트 앤빌을 더 주되, 7·8등에게 Reforger 보장은 버그라 수정". Set 18/19에서 같은 보정이 유지되는지는 **미확인**. | 【공식】https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-17-1/ , 17.2 노트 |

### 3. 회전초밥(캐러셀)

| 항목 | 실제 TFT | 출처 / 세트·패치 |
|---|---|---|
| 1-1 오프닝 캐러셀 | **현재 없음.** 2023-06 Region Portals(Set 9)가, 2024-11 Opening Encounters(Set 13)가 대체. 즉 "1-1 모두 동시에 고르는 회전초밥"은 최근 세트에 존재하지 않는다. | 【커뮤니티】senseos 라운드 가이드(Riot 글 인용), https://turbosmurfs.gg/?p=9555 ("Stage 1 is an opening encounter followed by three monster rounds") |
| 정기 캐러셀 | 스테이지 2부터 **x-4** (2-4, 3-4, 4-4 …). Set 17(Space Gods)에는 **캐러셀이 아예 없었고** 신의 제단(Realm of the Gods)으로 대체, **Set 18에서 복귀**("Carousel has returned"), 19.1에서도 존재(2코/3코 캐러셀 제거 등 조정). | 【공식】17.1, 18.1, 19.1 노트 |
| 선택 순서 | **체력 낮은 플레이어부터**, 두 명씩 풀려난다(나머지는 순서대로 대기). 18.6에서 대기 시간 소폭 단축. 낮은 체력으로 일부러 우선권을 얻는 전략이 있으며 체력 손실 위험이 있다. 이 순서 규칙은 공식 문서가 아니라 **위키·가이드 설명**이다. | 【커뮤니티】https://wiki.leagueoflegends.com/en-us/TFT:Carousel (검색 요약 기준, 직접 열람은 403으로 실패), turbosmurfs 가이드 ("The two players on the lowest health pick first"), 【공식】18.6 노트("Slightly shortened Carousel release wait time") |
| 무엇이 놓이는가 | **기물 한 마리 + 그 기물이 든 아이템 1개** 단위(약 9개 라인업, 공통 하나의 회전목마). 아이템을 보고 고르고 기물은 무시하는 것이 정석. 18.1에서 "더 많은 기물 또는 더 높은 코스트 기물이 나올 수 있게" 변경, 19.1에서 2·3코스트 전용 캐러셀 제거. 아이템이 재료인지 완성템인지의 단계별 분포는 최신 세트 기준 **미확인**(구버전 10.19 노트에는 후반 캐러셀이 완성템 절반이라는 기록). | 【커뮤니티】wiki 요약, turbosmurfs, 【공식】18.1/19.1 노트 |

### 4. 증강

| 항목 | 실제 TFT | 출처 / 세트·패치 |
|---|---|---|
| 등장 라운드 | **2-1, 3-2, 4-2**, 각 3택 1. 오프닝 인카운터가 바꾸기도 함(예: Set 17 "Stage Three Augments"는 3-1·3-2·3-3). | 【커뮤니티】https://senseos.gg/guides/tft/how-augments-work/ (Riot 노트 인용, Set 18 18.6 기준) |
| 등급 체계 | **실버 < 골드 < 프리즘**. 한 라운드에 제시되는 3개는 **같은 등급**. 판마다 등급 패턴이 다르다(예: 골드/실버/골드). | 같은 출처 |
| 등급 분포 | Riot이 마지막으로 공개한 분포는 **Set 17, 17.2(2026-04-28)**: 프리즘/골드/골드 2%, 프리즘/실버/골드 4%, 프리즘/골드/프리즘 1%, 프리즘/실버/프리즘 1%, 골드/골드/골드 22%, 골드/실버/골드 18%. **합 48%이고 나머지 52% 패턴은 공개되지 않았다.** Set 18/19 분포는 미확인. 올프리즘 판은 오프닝 인카운터(Prismatic Party, 19.1의 "Prismatic Tour")로만. | 【공식】https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-17-2/ |
| 증강 풀 크기 | Set 18 데이터 400개 항목(금 183 / 실버 105 / 프리즘 81 / 등급 없음 31). 같은 이름의 증강이 I/II/III 등 등급별 버전을 가진다. | 【커뮤니티】senseos 증강 가이드 (CommunityDragon 데이터) |
| 리롤(증강 새로고침) | 13.12(2023-06)부터 **3개 옵션을 각각 따로 리롤**할 수 있다. 가이드는 "슬롯당 1회"라고 설명. 한 판 총 횟수·세트별 변동은 공식 노트에 **명시 없음(미확인)**, 증강으로 추가 리롤을 주는 경우도 있다. | 【공식】https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-13-12-notes/ ("Each Augment can be rerolled individually!"), 【커뮤니티】turbosmurfs ("reroll each slot once") |
| 최신 세트 변동 | 18.2부터 일부 증강은 로비당 1명 제한. 18.4/18.5에서 3-2 전용·4-2 전용 버전과 2-1 제외 증강이 생김(= **라운드별 증강 풀이 다름**). | 【커뮤니티】senseos 가이드 |

#### 4-1. 대표 유형별 예시와 수치 (Set 19, 등급은 tactics.tools 목록의 위치로 판정)

| 유형 | 증강(Set 19) | 효과 수치 | 등급 |
|---|---|---|---|
| 경제: 즉시 골드 | Crit Rune / Crit Rune+ | 골드 8 / 14 (+치명 1%) | 실버 |
| | Feeling Lucky / Feeling Lucky+ | 골드 12 (+동전 던져 4) / 18 (+6) | 실버 |
| | (4-2 전용) Gain 21 Gold / 28 Gold | 골드 21 / 28 | 골드 |
| | Advanced Loan / Advanced Loan+ | 골드 24 / 33, **다음 증강 등급 1단계 하락** | 골드 |
| | (프리즘) | 골드 22 + 최대 이자 10 / 골드 26·45 + 보유 골드 10당 리롤 1 | 프리즘 |
| 경제: 경험치 | Silver Spoon / Knowledge Download / Knowledge Download II | XP 10 / 20 / 30 | 실버 / 실버 / 골드 |
| 경제: 지속 수입 | Capital Gains / Capital Gains II | 이자만큼 저장해 3-3에 100% / 125% 지급 | 실버 / 골드 |
| | Hustler | 이자 포기, 매 전투 라운드 시작 +3골드 | 골드 |
| | (프리즘) | "지금 7골드 + 매 라운드 7골드" 형태 | 프리즘 |
| 경제: 리롤 | Rolling For Days | **무료 리롤 10회** | 실버 |
| | Epic Rolldown | **레벨 8 도달 시 무료 리롤 20회** | 골드 |
| | Keeping Tempo | 승리 시 무료 리롤 1회 | 실버 |
| 아이템 | Small Grab Bag | 재료 2개 | 실버 |
| | Big Grab Bag | 재료 3개 + 골드 2 + Reforger 1 | 골드 |
| | (2 comps + 골드 1 / 7) | 재료 2개 + 골드 1~7 (골드가 등급을 표현) | 골드 |
| | Nesting Anvils / + | 아티팩트 앤빌 → 컴포넌트 앤빌 → 골드 6 / 8 | 프리즘 |
| 전투: 스탯 | (라운드 12초 후 피해 증폭) | 12초 후 팀 피해 증폭 20%(실버), 35%(골드 쪽) | 실버~골드 |
| 시너지/상징/퀘스트 | Heartsteel·Ionic Spark·Pentakill 프리즘 퀘스트 | 해당 계열 기물 3 + 재료 2~3 + 골드 2~10 | 프리즘 |
| 연패 연계 | Calculated Loss | **패배 시 골드 2 + 무료 리롤 1** | 골드 |
| | (프리즘) | 다음 3번 패배마다 5코스트 기물 + 재료 2 | 프리즘 |
| | Called Shot | 연승을 +4로 설정, 골드 4 | 실버 |
| | Quick Streaks | 연승/연패 진행 2배, 골드 2 | 실버 |
| 혼합 | Birthday Reunion | 2성 2코 즉시 + 레벨 6에 재료 + 레벨 9에 2성 5코 | 골드 |
| | Late Game Specialist | 레벨 9 도달 시 골드 27 | 실버 |
| | Max Build | 무료 리롤 10 + 레벨 9에 리롤 3과 기물 복제기 | 골드 |

출처: 【커뮤니티】https://tactics.tools/info/augments (Set 19, 2026-12-04 시점 텍스트). 등급은 페이지 안의 Silver/Gold/Prismatic 구간 위치로 판정했다. **숫자는 19.1b 기준이며 세트 중 패치로 바뀐다.** 한국 서버·지역별 차이는 확인하지 않았다.

**경제 증강의 가치 환산 관찰**: 실버 즉시골드 8~18, 골드 21~33, 프리즘 22~45(+부가효과). XP 증강은 실버 10~20, 골드 30. 게임에서 4골드 = 4 XP이므로 1 XP ≈ 1골드 환산은 Riot 수치와 일관된다.

#### 4-2. 증강 선택이 순위에 미치는 영향 — 통계

- **정량 통계: 미확인.** op.gg·Mobalytics·MetaTFT의 증강별 평균 등수/Top4율 표는 JS 렌더링 또는 403이라 **수치를 수집하지 못했다.** Riot의 매치 API에는 증강 필드가 없다고 senseos가 정리한다(공식 데이터로 증강 승률을 계산할 방법이 없음).
- **정성적 근거(검색 요약 기준, 원문 직접 열람 못 함)**: Mobalytics 가이드는 Final Reserves가 평균 등수는 나쁘지만 승률은 높은 이유를 "레벨 9 덱을 노리는 사람이 주로 고른다"는 **선택 편향(survivorship)** 으로 설명한다. 즉 사이트의 증강별 평균 등수는 증강 효과가 아니라 **"그 증강을 고른 덱·실력"의 혼합**이다.
- 따라서 "증강이 순위를 몇 점 바꾼다" 같은 정량 주장을 보고서에 외부 통계로 인용하기 어렵다. 우리의 **강제 증강 실험(spec §6)** 이 오히려 편향 없는 인과 추정이다.

---

## 우리 설계와 비교

| 항목 | 실제 TFT | 우리 설계 (위치) | 판정 |
|---|---|---|---|
| 재료 종류 | 8종 + 스패출러(+Set 17/18 프라잉팬) | 3종 AD/AP/방어 (spec §5.7, plan Global Constraints) | **근사OK** — 8종을 AD(BFS·곡궁·장갑)/AP(막대·눈물)/방어(조끼·망토·벨트)로 묶은 축약. 단 실제 8종이 균등 드랍이면 AD:AP:방어 = 3:2:3(아래 제안 4) |
| 조합 규칙 | 2개 → 1개, 순서 무관, 같은 재료 2개 가능 | `craft(a,b)` 순서 무관, 3종 → 6가지 (plan Task 1) | **일치** (36 → 6으로 축소된 구조 동일) |
| 완성템 역할 | Riot은 아이템 공식 분류 없음, 재료 스탯으로 사실상 AD딜/AP딜/브루저/탱 | 완성템 6종 = 역할 6종 궁합 (spec §5.7) | **근사OK** — AD+방어 = 브루저, 방어+방어 = 탱 등 실제 구성과 대응이 자연스럽다 |
| 기물 역할 체계 | Set 15+: 피해유형 3 × 팀역할 6 = 최대 18 | 6역할 = {AD, AP} × {딜러, 브루저, 탱커 2종} (spec §5.3) | **근사OK** — Hybrid·Specialist·어쌔신 생략. "서포터 아님" 서술은 정확 |
| 기물 아이템 한도 | 완성템 3개 | `MAX_ITEMS_PER_UNIT=3` (plan Task 1) | **일치** |
| 완성템 중복 장착 | Set 15부터 가능(Unique 해제) | 제한 없음(궁합 보너스 합산) | **일치** |
| 재조합/분해 도구 | 리무버·리포저·앤빌 등 희소 소모품 존재 | 없음. 조합은 비가역, `보류` 행동으로 홀딩 (spec §7.1, plan Task 4) | **근사OK** — 실제도 기본은 비가역·도구는 희소. 구현 불필요 |
| 한 판 재료·완성템 개수 | 미확인(공개 통계 없음) | 재료 출처 PvE 1-2~1-4 + x-7, 회전초밥, 증강 (spec §5.7, plan Task 5·3) | **판정 불가** — 보고서에 "실제 기대값 미공개, 구조만 맞춤"으로 서술 |
| PvE 라운드 위치 | 1-2·1-3·1-4, 이후 x-7 | 동일 (spec §5.1, plan Task 5 SCHEDULE) | **일치** |
| PvE 드랍 방식 | 같은 등급·개수 오브, 내용 상이 / 못 잡으면 이월 | 승리 시 재료 1개(1-4는 2개), 패배 시 50%로 1개 (plan Task 3 `resolve_pve`) | **근사OK** |
| 로비 내 드랍 동일성 | 모두 같은 등급(14.5+) | 플레이어별 독립 랜덤 | **근사OK** (분산 소폭 큼) |
| 1-1 회전초밥 | **없음**(포탈→인카운터로 대체, 2023-06 이후) | 1-1 carousel (spec §5.1·§5.7, plan SCHEDULE) | **차이 큼(영향은 작음)** — 1-1은 전원 체력 동일이라 사실상 랜덤 순서 |
| x-4 회전초밥 | 스테이지 2부터 x-4 (Set 17 제외) | x-4 (spec §5.1) | **일치** |
| 선택 순서 | 체력 낮은 순(2명씩) | 체력 오름차순, 동률 랜덤, 순서대로 1명씩 (plan Task 5) | **일치(근사)** — 2명 동시 해방을 1명씩으로 단순화 |
| 선택 대상 | 기물+아이템 쌍 중 선택 | 재료 3종(AD/AP/방어) 중 선택, 남은 풀 = 생존자 수 만큼 균등 랜덤 | **근사OK** |
| 체력 하위 보정 | Set 17: 앤빌(재료 선택권), 18/19 유지 미확인 | 회전초밥 우선권만 (spec §5.7) | **근사OK** |
| 증강 라운드 | 2-1, 3-2, 4-2 | 동일 (spec §5.6, plan SCHEDULE) | **일치** |
| 증강 개수/택 | 3택 1, 풀 수백 개 | 14종 중 3택 1 (중복 불가) | **근사OK** — 풀 크기는 의도적 축소 |
| **증강 등급** | 실버/골드/프리즘, 한 라운드 3개 같은 등급, 패턴 확률 | **없음** (모든 증강 단일 등급) | **차이 큼** — 제안 1 |
| 증강 리롤 | 옵션별 개별 리롤(슬롯당 1회) | **없음** (AUGMENT 행동 0..2) | **차이 큼** — 제안 3 |
| 증강 유형 | 경제(골드/XP/이자/**무료 리롤**)·아이템·기물 지급·전투·시너지·연패 | 14종: 경제 4·아이템 2·전투 2·시너지 2·혼합 4 (spec §5.6) | **근사OK** — 단, **무료 리롤 증강이 빠짐** → 제안 2 |
| 즉시 골드량 | 실버 8~18, 골드 21~33, 프리즘 22~45 | 목돈 +18 (Task 1) | **근사OK** — 실버 상단~골드 하단 |
| 즉시 XP량 | 실버 10~20, 골드 30 | 급성장 XP +20 | **일치** (실버 20과 동일) |
| 이자 상한 | 기본 5, 증강으로 10까지(프리즘) | 5 → 7 (이자 확장) | **근사OK** |
| 연패형 증강 | 패배 시 골드 2 + 리롤 1(골드), 패배마다 보상(프리즘) | 패배의 미학: 연패 중 +2골드, 패배 피해 −20% | **근사OK** |
| 증강이 순위에 주는 영향 | 정량 통계 미확인(선택 편향 있음) | 강제 증강 밸런스 실험 (spec §6, plan Task 6) | **판정 불가(우리 방법이 더 엄밀)** |
| 게임 길이 | 평균 마지막 라운드 31.4 ≈ 5-6 | 최대 스테이지 7, 에이전트 약 50스텝 (spec §7.1) | **근사OK** — 에피소드는 탈락 시 종료되므로 문제 없음 |

---

## 보완 제안

최대 8개 중 7개를 낸다. 구현 비용은 Task 번호 기준 빌더(opus) 작업시간 추정이며, **밸런스 게이트(Task 6, 12/5 종료)를 지키는 것이 최우선**이라서 아래 순서대로 "넣으면 가장 이득이 큰 것"을 앞에 둔다. 제안 1~3은 spec §5.6/§7.1의 증강 규칙을 바꾸므로 **사용자 승인 필요**(spec의 "증강 14종 유지" 문구와 충돌).

| # | 우선순위 | 제안 | 근거 | 예상 비용 | 바꿀 곳 |
|---|---|---|---|---|---|
| 1 | **높음** | **증강 3등급(실버/골드/프리즘) 도입 — 가장 단순한 형태**: 같은 14종 효과를 등급별 배율로 3벌 만든다(예: 수치 배율 실버 0.7 / 골드 1.2 / 프리즘 1.9, 목돈 18 기준). **한 라운드에 제시되는 3개는 같은 등급**, 판마다 3라운드 등급 패턴을 뽑는다. 패턴 확률은 Riot 공개 6개 패턴(골드/골드/골드 22%, 골드/실버/골드 18%, 프리즘 포함 4패턴 합 8%)에 맞추고 나머지는 "실버 시작 패턴"으로 채운다(**나머지 52%는 Riot 비공개이므로 설계자 선택**임을 보고서에 명시). 관측에 등급 one-hot 3 추가. | 실제 증강의 핵심 변수는 효과 종류가 아니라 **등급(힘의 크기)**. 지금 설계는 모든 판이 같은 크기의 증강을 받아 "고점 판/망한 판" 분산이 약하고, 사용자가 말한 "랜덤 증강에 맞춰 운영" 중 **"얼마나 강한 증강을 받았느냐"** 가 빠진다. 수치 근거: 즉시골드 실버 8~18 · 골드 21~33 · 프리즘 22~45(Set 19) | 3 h | Task 1(`augments.py`에 `tier` 필드·배율 함수, `econ_score`/`combat_score` 등급 반영, 테스트 `test_econ_augments_balanced` 기대값 갱신), Task 5(`lobby` 증강 제시: 등급 패턴 추첨, `OBS_DIM` +3), Task 6(경제 증강 균형은 등급별로 평가). spec §5.6 문구 수정 |
| 2 | **높음** | **무료 리롤 증강 추가**: "리롤 뭉치: 즉시 무료 리롤 10회(실버)", "대규모 리롤: 레벨 8 도달 시 무료 리롤 20회(골드)" 형태. 기존 14종에 **15번째로 추가**하거나, 가치가 겹치는 `급성장`(XP+20)을 대체. `roll_until`이 무료 리롤을 먼저 소진. 골드 환산: 리롤 1회 = 2골드 → 10회 = 20골드(목돈과 동급이지만 **리롤 라인에만 쓸모**). | Set 19에 실제로 가장 흔한 경제 증강이 "골드 vs XP vs 무료 리롤"의 3갈래다(Rolling For Days 10회, Epic Rolldown 20회, Max Build 10회, Keeping Tempo 등). 골드는 어떤 라인에서나 같은 가치지만 무료 리롤은 **라인에 따라 가치가 달라** 우리 연구 질문("증강에 맞춰 라인을 바꾼다")을 가장 직접 시험한다. | 1.5 h | Task 1(`free_rerolls`·`free_rerolls_at_lv8` 필드, 증강 15종), Task 2(`PlayerState.free_rerolls`, `roll_until`에서 소진, 테스트 추가), spec §5.6 표·§7.2 관측(보유 증강 multi-hot 14→15) |
| 3 | **중간** | **증강 개별 리롤**: AUGMENT phase에서 행동 3·4·5 = "슬롯 0·1·2 리롤"(슬롯당 1회, 같은 등급·중복 불가 풀에서 재추첨). 사용한 슬롯은 마스크 False. | 13.12 공식("Each Augment can be rerolled individually"). 에이전트가 "내 아이템·상황에 맞는 증강을 찾아 리롤"하는 행동은 **증강에 적응하는 학습 신호**를 하나 더 만든다. 단 학습 난이도가 오르므로 제안 1·2 이후 시간 남을 때. | 1.5 h | Task 4(`action_mask` AUGMENT: 0..2 선택, 3..5 리롤. `ACTION_DIM` 96 안에 들어가므로 변경 없음), Task 5(Lobby 증강 phase 루프: 리롤 후 같은 phase 유지, 관측 갱신), 테스트 `test_every_phase_has_valid_action` |
| 4 | **중간** | **재료 드랍 분포를 AD : AP : 방어 = 3 : 2 : 3으로**(균등 1/3 대신). 실제 8종 재료가 균등 드랍이라고 가정하면 AD계 3종(소드·곡궁·장갑), AP계 2종(막대·눈물), 방어계 3종(조끼·망토·벨트)이 되기 때문. 증강·PvE·회전초밥 "남은 재료 풀"에 모두 적용. | AP 캐리는 재료가 더 귀하므로 "아이템 상황에 맞는 AD/AP 선택"이 중립적이지 않게 된다 → 현실적. **단 "랜덤 재료가 8종 균등"은 공식 확인하지 못한 가정**이므로 보고서에 가정으로 표기. 봇의 "많은 쪽을 고른다" 규칙이 AD 쪽으로 쏠리면 밸런스 게이트에 영향 → AP 라인 파워를 소폭 올려 보정. | 0.5 h | Task 1 `config.py`(`COMPONENT_WEIGHTS`), Task 3 `resolve_pve`·Task 5 드랍 샘플러·Task 2 `apply_augment`의 랜덤 재료. Task 6 재조정 |
| 5 | **낮음** | **1-1 회전초밥 제거**: 스테이지 1은 1-1 오프닝 + PvE 3라운드로만 구성하고 회전초밥은 x-4(스테이지 2부터)만. 대신 1-2~1-4 PvE 재료 개수를 기존 총량과 맞게 조정. | 2023-06 이후 최근 세트엔 1-1 캐러셀이 없고, 전원 체력 100이라 우선권 의미도 없다. 설계 변경 없이 보고서에 근거로 써도 됨. | 0.5 h | Task 5 `SCHEDULE`, `test_every_phase_has_valid_action`, spec §5.1 |
| 6 | **낮음** | **체력 하위 보정(재료 선택권)**: PvE 드랍을 체력 하위 N명(예: 4명)에겐 랜덤 대신 "재료 1개 선택(CAROUSEL phase 재사용)". | Set 17(17.1/17.2)에서 하위 체력에게 앤빌을 주는 보정이 있었다. **Set 18/19 유지 여부는 미확인**이라 제안은 보류 가능. 연패 운영의 보상이 이미 회전초밥 우선권으로 반영돼 있어 우선순위 낮음. | 1 h | Task 5 (PvE 후 phase 삽입), Task 4 마스크 |
| 7 | **낮음** | **보고서 문장 추가(구현 0)**: ① "증강 등급·종류별 순위 효과의 외부 통계는 선택 편향이 있어 사용하지 않고, 강제 증강 실험으로 대체한다." ② "분해 도구(Remover/Reforger)는 희소 소모품이라 모델링하지 않았다(`보류` 행동으로 대체)." ③ "한 판 재료 기대값은 공개 통계가 없어 구조만 반영." | 위 3가지는 평가자(교수+LLM)가 "왜 이렇게 단순화했나"를 물을 지점. 근거는 이 문서 §조사 결과 4-2, 1, 2. | 0.2 h | 보고서(PPT) 환경 설계·한계 슬라이드 |

### 제안 간 의존·일정 메모
- 1·2는 같은 Task(1·2·5)를 건드리므로 **한 번에 묶어서** Task 1 워커에게 넘기는 것이 안전하다. 합계 약 4.5 h. spec의 "12/5 종료까지 밸런스 게이트" 일정상 부담스러우면 **2번만** 먼저(1.5 h) 하고 1번은 "향후 과제"로 두는 대안도 가능(그 경우 보고서에 "등급 미구현" 명시).
- 3은 에이전트 학습 난이도를 올리므로(행동 3개 추가, 마스크 phase 내부 반복) 12/6 이전에 안정화가 안 되면 **버린다**.
- 4는 값 한 줄 변경이라 비용이 적지만 밸런스 게이트 재조정이 필요하다. 1~2와 같은 이터레이션에 묶어서 한 번만 조정하는 것이 좋다.
- 어떤 제안도 "실제 TFT를 그대로 재현"하자는 것이 아니다. 모두 추상 수치 몇 개와 마스크 몇 줄의 변경이다.

---

## 출처 목록

【공식 Riot】
- 13.12 패치노트(증강 개별 리롤): https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-13-12-notes/
- 14.5 패치노트(루팅 분배, Set 10): https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-14-5-notes/
- Roles Revamped and Item Changes(Set 15): https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/roles-revamped-and-item-changes/
- 17.1 / 17.2 패치노트(Space Gods: 캐러셀 대체, 증강 등급 분포): https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-17-1/ , https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-17-2/
- 18.1 / 18.6 패치노트(캐러셀 복귀, 루팅 이월, 대기시간): https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-18-1 , https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-18-6/
- 19.1 패치노트(Set 19, 2026-12-01): https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-19-1/

【커뮤니티/서드파티】
- 증강 규칙 가이드(Set 18, 18.6 기준): https://senseos.gg/guides/tft/how-augments-work/
- 라운드·스테이지·루팅 가이드(Set 18): https://senseos.gg/guides/tft/rounds-and-stages/
- Set 19 증강 목록: https://tactics.tools/info/augments
- Set 19 아이템 목록: https://tactics.tools/info/items
- 아이템 재료·조합 가이드: https://metabot.gg/en/TFT/guides/tft-items-components-recipes-how-to-combine
- Set 18 아이템 치트시트: https://metabot.gg/en/TFT/18/items/cheat-sheet
- 초보 가이드(Set 19): https://turbosmurfs.gg/?p=9555
- 구버전 PvE 드랍 설명(2019, 참고용·현재 규칙 아님): https://www.esportstales.com/teamfighttactics/item-and-gold-drop-rate-by-pve-round
- 캐러셀 위키(직접 열람은 403, 검색 요약만 사용): https://wiki.leagueoflegends.com/en-us/TFT:Carousel
- 증강 통계 사이트(수치 수집 실패): https://tft.op.gg/meta-trends/augments

## 미확인 목록(요약)
1. 한 판 평균 재료·완성템 총개수, 스테이지별 PvE 드랍 기대값(공식·서드파티 모두 비공개).
2. Set 18/19의 증강 등급 분포, 증강 리롤 총 횟수.
3. Set 18/19에서 체력 하위 보정(앤빌) 유지 여부, 최신 세트 캐러셀의 재료/완성템 분포.
4. Item Remover / Reforger / Magnetic Remover의 정확한 반환 규칙, Set 19의 프라잉팬 존재.
5. 증강별 평균 등수 정량 통계(수집 실패) 및 증강 선택이 순위에 주는 순수 효과.
6. 완성템 36종의 개별 레시피 쌍(Set 18 치트시트와 Set 19 목록은 대조했으나 쌍별 재검증은 안 함).
