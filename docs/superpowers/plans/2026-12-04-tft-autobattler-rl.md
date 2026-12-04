# TFT식 오토배틀러 RL 에이전트 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> **이 프로젝트의 실행 방식 (사용자 결정, spec §13):** 메인 세션은 오케스트레이터. 각 Task는 Orca 워커가 수행 — `orca orchestration worker-start --environment local --worktree current --agent claude --model <id> --effort <level> --spec-file <file>`. 각 Task 제목 옆 **[tier]** 가 모델을 정한다: **[opus]** = `claude-opus-5-5`/high, **[sonnet]** = `claude-sonnet-5-5`/high, **[haiku]** = `claude-haiku-5-5`/medium.

**Goal:** 증강·아이템에 맞춰 운영을 학습하는 RL 에이전트(DQN, PPO)를 직접 만든 8인 로비 TFT식 시뮬레이터에서 학습·평가·분석하고, GitHub 공개 저장소 + README + .pptx 보고서로 제출한다.

**Architecture:** 순수 Python/NumPy 시뮬레이터(`tftrl` 패키지): 플레이어 경제 → 상점/기물 보유 → 보드 파워 → 전투 → 로비(8인, 스케줄, 순위) → 단일 에이전트 Gym 스타일 `TFTEnv`(에이전트 = 0번 플레이어, 나머지 7명은 규칙 봇). 멀티프로세스 `VecEnv`로 병렬 수집, PyTorch DQN/PPO는 GPU에서 업데이트. 학습·평가 스크립트가 CSV 로그를 남기고 `analyze.py`가 그래프·표를 만든다.

**Tech Stack:** Python 3.13 (uv venv), numpy, pandas, matplotlib, torch (CUDA 12.x wheel), pytest, python-pptx. Windows 11 / PowerShell, RTX 4060 8GB, 16 논리 코어.

**Spec:** `docs/superpowers/specs/2026-12-04-tft-autobattler-rl-design.md`

## Global Constraints

- 마감 2026-12-09 23:59 (가정). 실험(Task 11)은 12/7 시작, 분석 12/8, 보고서 12/9.
- 모든 코드는 직접 작성(인터넷 코드 복붙 금지 — 표절 검사). 참고는 가능.
- 실제 TFT 챔피언 이름·스킬 사용 금지. 기물은 가상 이름 `"{cost}코 {역할}"`.
- 역할 6종: AD 딜러, AP 딜러, AD 브루저, AP 브루저, 순수 탱커, CC 탱커. 기물 30개(코스트 1–5 × 6).
- 재료 3종(AD, AP, 방어), 완성템 6종(AD 딜템=AD+AD, AP 딜템=AP+AP, 범용 딜템=AD+AP, AD 브루저템=AD+방어, AP 브루저템=AP+방어, 탱템=방어+방어). 궁합표는 spec §5.7 그대로.
- 증강 15종(spec §5.6 표, 14종 + 리롤 뭉치) × 등급 3(실버 ×0.7 / 골드 ×1.2 / 프리즘 ×1.9). 경제 증강의 골드 환산 가치(등급 배율 전 기준치) 18–20 목표, **1 XP = 1골드**, 무료 리롤 1회 = 2골드.
- 보상(종료 시만): ranker `[+1.0, +0.7, +0.45, +0.2, -0.35, -0.65, -1.0, -1.4]`, symmetric `[+1.0, +0.71, +0.43, +0.14, -0.14, -0.43, -0.71, -1.0]`, ranker_centered = ranker − mean(ranker) (index = 순위−1).
- 실제 TFT 수치(spec §5.2, `docs/research/` 근거)를 그대로 쓴다. 스케줄에 1-1 회전초밥 없음.
- 설계 문서가 정한 "덜어내는 순서": 일정이 밀리면 증강 등급 → 리롤 뭉치 순으로 뺀다(코드에서 `AUG_TIERS_ENABLED`, `FREE_REROLL_AUG_ENABLED` 플래그로 끌 수 있게). 상점 희석은 `SHOP_DILUTION_ENABLED` 플래그 — 밸런스 게이트 실패 시 끈다.
- 라운드 행동 96개 = 레벨업 2 × 리롤 기준 4 × 라인 6 × 보드 운용 2. 단일 이산 행동 공간 크기 96 + phase별 마스크.
- 시드 고정 재현성: 같은 seed → 같은 게임 결과.
- 밸런스 게이트(spec §6): 라인 봇 3종 평균 등수 각각 3.5–5.5 (랜덤봇 제외). 12/5 종료까지 미달이면 가장 근접한 설정으로 진행하고 미달 사항 기록.
- 워커는 자기 Task의 파일만 수정·커밋 (`git add <경로들>`; `git add -A` 금지). `index.lock` 충돌 시 잠시 후 재시도.

## Review Focus

1. **동시 탈락**: 같은 라운드에 2명 이상(에이전트 포함) 체력 0 → 그 라운드 시작 체력이 낮았던 쪽이 하위, 동률은 시드 기반 랜덤. 순위·보상이 정확해야 함 → Task 5 `test_simultaneous_elimination_ranks`.
2. **골드 음수 금지**: 레벨업·리롤·구매를 골드 부족 상태에서 지시해도 가능한 만큼만 하고 골드 ≥ 0 → Task 3 `test_actions_never_make_gold_negative`.
3. **기물 풀 보존**: 모든 플레이어 보유 사본 + 풀 잔량 = 초기 풀 크기(판매 시 반환) → Task 3 `test_pool_conservation`.
4. **마스크에 유효 행동이 항상 ≥1개**: 재료가 짝이 안 맞는 조합 phase, 회전초밥에 원하는 재료가 없을 때 등 → Task 4 `test_every_phase_has_valid_action`, Task 5 랜덤 롤아웃 테스트.
5. **에이전트가 끝까지 살아남는 경우 / 홀수 인원 매칭**: 7-6 종료 시 체력 순 순위, 홀수면 고스트 대전(고스트 결과는 고스트 원본의 체력에 영향 없음) → Task 5 `test_game_ends_at_final_round`, `test_odd_players_ghost`.

---

## File Structure

```
pyproject.toml                 # uv project, deps, pytest config
README.md
src/tftrl/__init__.py
src/tftrl/config.py            # 모든 상수: 경제·레벨표·상점확률·풀 크기·전투·스케줄·보상표
src/tftrl/units.py             # Role, Unit, UNITS(30), star_of(), unit_base_power()
src/tftrl/items.py             # Component, Item, craft(), fit_bonus()
src/tftrl/augments.py          # Augment(효과 필드), AUGMENTS(14), econ_score(), combat_score()
src/tftrl/player.py            # PlayerState, 경제 연산, 상점/구매/판매, 리롤
src/tftrl/board.py             # 보드 구성, 아이템 장착, board_power(), cc_reduction()
src/tftrl/combat.py            # win_prob(), loss_damage(), resolve_pvp(), resolve_pve()
src/tftrl/actions.py           # Phase, RoundAction, decode/encode, 마스크
src/tftrl/lobby.py             # Lobby: 스케줄, phase 진행, 증강 제시, 회전초밥, 드랍, 탈락/순위
src/tftrl/bots.py              # RerollBot, FourCostBot, HighValueBot, RandomBot
src/tftrl/env.py               # TFTEnv (관측 인코딩, 보상, 에피소드 로그)
src/tftrl/vec_env.py           # SubprocVecEnv (자동 reset, 마스크 배치)
src/tftrl/agents/networks.py   # MLP, masked_logits()
src/tftrl/agents/dqn.py        # DQNAgent
src/tftrl/agents/ppo.py        # PPOAgent
src/tftrl/stats.py             # mean_ci() (t-분포 표 하드코딩)
scripts/balance_check.py
scripts/benchmark_env.py
scripts/train.py
scripts/evaluate.py
scripts/run_experiments.ps1
scripts/analyze.py
tests/...                      # 모듈별 test_*.py
runs/ (gitignore)  results/  figures/  models/  report/
docs/related_work.md
docs/research/r1~r4_*.md       # 실제 TFT 조사 결과 (2026-12-04, 완료)
```

**실제 TFT 조사 반영 (2026-12-04, 사용자 승인)**: 경제 수치 동기화, 1-1 회전초밥 제거, 패배 피해 = 승자 레벨 연동, 판매 −1, 상점 희석, 재료 3:2:3, 증강 15종(리롤 뭉치) + 등급 3, 랜덤 로비 학습 + 봇 파워 노이즈, 봇 표준 레벨 곡선·"질 수 있는 판 2번" 규칙, 밸런스 검증 지표 추가(게임 길이·레벨 곡선·파워비 승률·k 민감도), ranker_centered(시간 남으면). 근거는 `docs/research/`.

**빌더 재량으로 확정한 설계 세부(spec "제안" 항목의 구체화)**: 라인 진행도는 추상 0–1 값 대신 **실제 기물 사본 수**로 구현한다(진행도 = 보유 타깃 사본 / 목표 사본). 이렇게 하면 같은 라인 봇끼리의 경합(풀 고갈)과 피벗 비용(판매 환급만 받고 리롤 골드는 손실)이 자연스럽게 생긴다. spec §5.4의 "30% 이전" 상수는 쓰지 않는다.

---

### Task 0: 저장소·환경 준비 [haiku]

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/tftrl/__init__.py`, `tests/test_smoke.py`
- Modify: git 브랜치 이름 `master` → `main`

**Interfaces:**
- Produces: `uv run pytest` 동작, `import tftrl`, `torch.cuda.is_available() == True`, GitHub 원격 `origin`.

- [ ] **Step 1:** `git branch -m master main`
- [ ] **Step 2:** `uv init --package --name tftrl --python 3.13 --no-readme` 후 `pyproject.toml`에 deps: `numpy`, `pandas`, `matplotlib`, `python-pptx`, `torch`(CUDA 인덱스: `[[tool.uv.index]] name="pytorch-cu128" url="https://download.pytorch.org/whl/cu128" explicit=true` + `[tool.uv.sources] torch={index="pytorch-cu128"}`), dev: `pytest`. `[tool.pytest.ini_options] testpaths=["tests"]`.
- [ ] **Step 3:** `.gitignore`: `.venv/`, `runs/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`
- [ ] **Step 4:** `tests/test_smoke.py`:
```python
def test_import():
    import tftrl  # noqa
def test_cuda():
    import torch
    assert torch.cuda.is_available()
```
- [ ] **Step 5:** `uv sync` 후 `uv run pytest -q` → Expected: `2 passed`. cu128이 실패하면 cu126으로 바꿔 재시도하고 보고.
- [ ] **Step 6:** 커밋: spec·plan 문서 포함 `git add pyproject.toml uv.lock .gitignore src tests docs` → `git commit -m "chore: project scaffold with uv, torch cuda"`
- [ ] **Step 7:** `gh repo create tft-autobattler-rl --public --source . --remote origin --push` → Expected: 원격 URL 출력. URL을 보고에 포함.

---

### Task 1: 정적 데이터 — config, 기물, 아이템, 증강 [opus]

**Files:**
- Create: `src/tftrl/config.py`, `src/tftrl/units.py`, `src/tftrl/items.py`, `src/tftrl/augments.py`
- Test: `tests/test_units.py`, `tests/test_items.py`, `tests/test_augments.py`

**Interfaces:**
- Produces:
  - `config`: `START_HP=100`, `ROLL_COST=2`, `XP_COST=4` (4골드→4XP), `PASSIVE_XP=2` (1-3부터, 라운드 시작 시), `BASE_INCOME=5`, `EARLY_INCOME={(1,2):2,(1,3):2,(1,4):3,(2,1):4}` (그 외 BASE_INCOME), `WIN_GOLD=1`, `INTEREST_PER=10`, `INTEREST_CAP=5`, 연속 보너스는 함수로: |streak| 2–4 → +1, 5 → +2, ≥6 → +3, `LEVEL_XP={2:2,3:6,4:10,5:20,6:36,7:60,8:68}` (key=현재 레벨, value=다음 레벨까지 필요 XP; 시작 레벨 2, 최대 9), `SHOP_SLOTS=5`, `SHOP_ODDS` (레벨→코스트1..5 확률, 합 1):
    `2:[1,0,0,0,0] 3:[.75,.25,0,0,0] 4:[.55,.30,.15,0,0] 5:[.45,.33,.20,.02,0] 6:[.30,.40,.25,.05,0] 7:[.16,.30,.43,.10,.01] 8:[.15,.20,.32,.30,.03] 9:[.10,.17,.25,.33,.15]`,
    `POOL_SIZE={1:30,2:25,3:18,4:10,5:9}`, `N_DISTINCT={1:14,2:13,3:14,4:14,5:10}`, `SHOP_DILUTION_ENABLED=True`, `COMPONENT_WEIGHTS={AD:3/8, AP:2/8, DEF:3/8}`, `COST_POWER={1:1.0,2:1.35,3:1.8,4:2.5,5:3.4}`, `STAR_MULT={1:1.0,2:1.64,3:2.7}`, `REROLL_3STAR_BONUS=1.3`, `MAX_STAR_BY_COST={1:3,2:3,3:3,4:2,5:2}`, `FIT_BONUS={"fit":0.40,"partial":0.20,"none":0.10}`, `MAX_ITEMS_PER_UNIT=3`, `MAX_ITEMS=9`, `WIN_K=3.0` (기본값; 환경 인자로 덮어쓰기 가능), `STAGE_DAMAGE={1:0,2:2,3:6,4:7,5:10,6:12,7:17}`, `LOSS_STREAK_BOARD_MULT=0.5`, `REWARD_TABLES={"ranker":[...], "symmetric":[...], "ranker_centered":[...]}` (Global Constraints 값), `MAX_STAGE=7`, `AUG_TIERS_ENABLED=True`, `FREE_REROLL_AUG_ENABLED=True`, `AUG_TIER_MULT={0:0.7,1:1.2,2:1.9}` (0 실버/1 골드/2 프리즘), `AUG_TIER_PATTERNS` = spec §5.6의 10개 (패턴, 확률) 쌍 — 확률 합 1, `BOT_POWER_NOISE_SIGMA=0.1`.
  - `units.Role` (Enum): `AD_CARRY, AP_CARRY, AD_BRUISER, AP_BRUISER, PURE_TANK, CC_TANK`; `Unit(id:int, cost:int, role:Role, name:str)` frozen dataclass; `UNITS: list[Unit]` (id = (cost-1)*6 + role.index, 30개); `star_of(copies:int, cost:int) -> int` (0이면 0, ≥9→3, ≥3→2, ≥1→1, MAX_STAR_BY_COST로 상한); `unit_base_power(unit, star) -> float` = COST_POWER×STAR_MULT (+ cost≤3 & star 3이면 ×REROLL_3STAR_BONUS).
  - `items.Component` (Enum `AD, AP, DEF`), `items.Item` (Enum `AD_CARRY_ITEM, AP_CARRY_ITEM, HYBRID_ITEM, AD_BRUISER_ITEM, AP_BRUISER_ITEM, TANK_ITEM`); `craft(a:Component, b:Component) -> Item` (순서 무관); `RECIPE: dict[Item, tuple[Component,Component]]`; `fit(item, role) -> str` ∈ {"fit","partial","none"} — spec §5.7 표.
  - `augments.Augment` frozen dataclass 필드(기본 0): `id, name, gold_now, xp_now, interest_cap_bonus, gold_per_round, components_now, carry_item_now, power_mult, enemy_mult, reroll_extra_copy_prob, line_power_mult, win_gold, lose_streak_gold, damage_taken_mult(기본 1.0), level9_power_mult, free_rerolls, tags: frozenset[str]` ; `AUGMENTS: list[Augment]` (15, spec §5.6 순서, 마지막이 리롤 뭉치; `FREE_REROLL_AUG_ENABLED=False`면 `active_augments()`가 14개만 반환); `scaled(aug, tier:int) -> Augment` (수치 필드에 `AUG_TIER_MULT[tier]` 곱; 정수 의미 필드(`gold_now, xp_now, interest_cap_bonus, components_now, carry_item_now, free_rerolls`)는 반올림 후 최소 1(원래 0이면 0); `damage_taken_mult`는 `1 - (1-x)×mult`; `AUG_TIERS_ENABLED=False`면 tier 무시하고 배율 1.0); `sample_tier_pattern(rng) -> tuple[int,int,int]`; `econ_score(aug) -> float`, `combat_score(aug) -> float`.
- 증강 수치 (등급 배율 전 기준치; 금고·황금아이템은 밸런스 목표에 맞춰 조정): 목돈 gold_now=18 / 급성장 xp_now=20 / 이자확장 interest_cap_bonus=2 / 금고 gold_per_round=1 / 재료꾸러미 components_now=2 / 완성품 carry_item_now=1 / 강화 power_mult=0.12 / 약화 enemy_mult=0.10 / 리롤도우미 reroll_extra_copy_prob=0.5 / 상징 line_power_mult=0.15 / 전리품 win_gold=1, power_mult=0.05 / 황금아이템 components_now=1, gold_per_round=0.5(=2라운드마다 1, 누적 소수 골드) / 패배의미학 lose_streak_gold=2, damage_taken_mult=0.8 / 큰그림 xp_now=8, level9_power_mult=0.10 / 리롤뭉치 free_rerolls=10.
- `econ_score` 정의: `gold_now + xp_now + 20*gold_per_round + 8*interest_cap_bonus + 10*lose_streak_gold + 10*win_gold + 2*free_rerolls` (20 = 2-1 이후 기대 잔여 라운드 근사; 문서화). `combat_score`: `100*(power_mult + enemy_mult + line_power_mult + level9_power_mult) + 10*components_now + 25*carry_item_now + 30*reroll_extra_copy_prob + 30*(1-damage_taken_mult)`.

- [ ] **Step 1: 실패 테스트 작성**
```python
# tests/test_units.py
def test_thirty_units_six_per_cost():
    assert len(UNITS) == 30 and all(sum(u.cost == c for u in UNITS) == 6 for c in range(1, 6))
def test_star_of():
    assert [star_of(n, 2) for n in (0,1,3,8,9)] == [0,1,2,2,3]
    assert star_of(9, 4) == 2
def test_unit_power_scaling():
    u2 = next(u for u in UNITS if u.cost == 2)
    assert unit_base_power(u2, 3) == pytest.approx(1.35*2.7*1.3)
    u4 = next(u for u in UNITS if u.cost == 4)
    assert unit_base_power(u4, 2) == pytest.approx(2.5*1.64)
# tests/test_items.py
def test_craft_table():
    assert craft(Component.AD, Component.DEF) == craft(Component.DEF, Component.AD) == Item.AD_BRUISER_ITEM
    assert craft(Component.AD, Component.AP) == Item.HYBRID_ITEM
    assert craft(Component.DEF, Component.DEF) == Item.TANK_ITEM
def test_fit():
    assert fit(Item.AP_CARRY_ITEM, Role.AP_CARRY) == "fit"
    assert fit(Item.AP_CARRY_ITEM, Role.CC_TANK) == "partial"
    assert fit(Item.HYBRID_ITEM, Role.AD_CARRY) == "partial"
    assert fit(Item.TANK_ITEM, Role.CC_TANK) == "fit"
    assert fit(Item.AD_CARRY_ITEM, Role.PURE_TANK) == "none"
# tests/test_augments.py
def test_fifteen_augments_unique_ids():
    assert len(AUGMENTS) == 15 and len({a.id for a in AUGMENTS}) == 15
def test_econ_augments_balanced():
    econ = [a for a in AUGMENTS if "econ" in a.tags and "hybrid" not in a.tags]
    assert all(16 <= econ_score(a) <= 22 for a in econ)
def test_tier_scaling():
    gold = next(a for a in AUGMENTS if a.name == "목돈")
    assert [scaled(gold, t).gold_now for t in (0, 1, 2)] == [13, 22, 34]
    assert scaled(next(a for a in AUGMENTS if a.name == "패배의 미학"), 2).damage_taken_mult == pytest.approx(1 - 0.2*1.9)
def test_tier_patterns_sum_to_one():
    assert abs(sum(p for _, p in AUG_TIER_PATTERNS) - 1) < 1e-9 and len(AUG_TIER_PATTERNS) == 10
def test_shop_odds_sum_to_one():
    assert all(abs(sum(v) - 1) < 1e-9 for v in SHOP_ODDS.values())
def test_real_tft_numbers():
    assert LEVEL_XP[7] == 60 and LEVEL_XP[8] == 68 and SHOP_ODDS[9] == [.10,.17,.25,.33,.15]
    assert STAGE_DAMAGE[3] == 6 and STAGE_DAMAGE[4] == 7
```
- [ ] **Step 2:** `uv run pytest tests/test_units.py tests/test_items.py tests/test_augments.py -q` → FAIL (import error)
- [ ] **Step 3:** 위 Interfaces 그대로 구현.
- [ ] **Step 4:** 같은 명령 → PASS
- [ ] **Step 5:** `git add src/tftrl/config.py src/tftrl/units.py src/tftrl/items.py src/tftrl/augments.py tests/test_units.py tests/test_items.py tests/test_augments.py` → `git commit -m "feat: static game data (units, items, augments, config)"`

---

### Task 2: 플레이어 경제·상점 [opus]

**Files:**
- Create: `src/tftrl/player.py`, `src/tftrl/pool.py`
- Test: `tests/test_player.py`

**Interfaces:**
- Consumes: Task 1 전부.
- Produces:
  - `pool.UnitPool(rng: np.random.Generator)`: `remaining: np.ndarray[30]`, `roll_shop(level:int) -> list[int]` (SHOP_SLOTS개 unit id. 코스트는 SHOP_ODDS로 뽑고, `SHOP_DILUTION_ENABLED`면 확률 `6/N_DISTINCT[c]`로만 우리 기물 — 그 안에서 잔량 비례 — 아니면 -1(구매 불가 빈칸). 잔량 0인 코스트도 -1), `take(uid)`, `give_back(uid, n)`; `sample_component(rng) -> Component` (`COMPONENT_WEIGHTS`, 모든 랜덤 재료 획득에 사용).
  - `player.PlayerState` dataclass: `pid, hp=100, gold=0, level=2, xp=0, streak=0` (양수 연승, 음수 연패), `copies: np.ndarray[30] int`, `components: list[Component]`, `items: list[Item]`, `augments: list[tuple[Augment,int]]` ((증강, 등급)), `free_rerolls: int=0`, `line: int` (0..5), `loss_mode: bool`, `alive=True`, `fractional_gold: float=0`, `power_noise: float=1.0` (봇 판 단위 노이즈).
  - 라인 정의 `LINE_TARGETS: dict[int, list[int]]` (unit id 목록): line = `kind*2 + dmg` (kind 0 리롤/1 4코/2 고밸류, dmg 0 AD/1 AP). 리롤: `[(2, X_CARRY), (3, X_BRUISER)]`; 4코: `[(4, X_CARRY), (4, X_BRUISER), (4, PURE_TANK), (4, CC_TANK)]`; 고밸류: `[(5, X_CARRY), (5, X_BRUISER), (5, PURE_TANK), (5, CC_TANK)]`. `TARGET_COPIES`: 리롤 9, 4코·고밸류 3. `line_progress(p, line) -> float` = Σmin(copies,목표)/Σ목표.
  - `income(p) -> int`: 기본 수입(스테이지1은 STAGE1_INCOME) + 이자 min(gold//10, 5+aug보너스) + 연속 보너스 + 증강 수입. 실제 지급은 `grant_income(p, stage, round_idx)`.
  - `buy_xp_to_next_level(p) -> None` (골드로 4XP씩, 다음 레벨 도달 또는 골드<4까지, 레벨 9에선 no-op), `add_xp(p, n)` (레벨업 처리).
  - `shop_and_buy(p, pool, shop:list[int]) -> None`: 자동 구매 규칙 (모든 플레이어 공통) — (1) 라인 타깃이고 목표 사본 미만이며 골드 충분 → 구매 (2) 보드가 덜 찼으면(보유 고유 기물 수 < 레벨) 가장 비싼 살 수 있는 기물 구매 (3) 아니면 패스. 보드 초과분은 `trim_bench(p, pool)`이 가장 약한 비타깃 기물을 판매. 환급 = `sell_value(cost, copies)` = `cost × copies − (cost ≥ 2일 때 합성 기물 수: copies//9 + (copies%9)//3)`, 사본은 풀로 반환.
  - `roll_until(p, pool, floor:int, max_rolls:int=60) -> int` (먼저 `p.free_rerolls`를 소진 — 리롤 기준이 None이 아니면 floor와 무관하게; 그다음 골드−2 ≥ floor인 동안 리롤+자동구매; 총 리롤 횟수 반환). 리롤 기준 매핑: `ROLL_FLOORS = [None, 50, 20, 0]` (None = 리롤 안 함, 무료 리롤도 안 씀; 50은 "50 초과분만").
  - `apply_augment(p, aug, tier, rng)` (`scaled(aug, tier)`를 `p.augments`에 저장하고 즉시 효과 적용: 골드·XP·재료(`sample_component`)·완성템(AD/AP 딜템 랜덤)·무료 리롤).

- [ ] **Step 1: 실패 테스트**
```python
def test_interest_and_cap():
    p = PlayerState(pid=0); p.gold = 57
    assert interest(p) == 5; p.gold = 37; assert interest(p) == 3
def test_streak_bonus():
    assert [streak_bonus(s) for s in (1, 2, -3, 4, -5, 6, -7)] == [0, 1, 1, 1, 2, 3, 3]
def test_shop_dilution():
    rng = np.random.default_rng(3); pool = UnitPool(rng)
    uid = next(u.id for u in UNITS if u.cost == 2)
    hits = sum(s == uid for _ in range(20000) for s in pool.roll_shop(6))
    assert abs(hits / 100000 - 0.40 / 13) < 0.004
def test_free_rerolls_used_first():
    rng = np.random.default_rng(4); pool = UnitPool(rng); p = PlayerState(pid=0); p.gold, p.free_rerolls = 10, 5
    rolls = roll_until(p, pool, floor=50); assert rolls == 5 and p.free_rerolls == 0
def test_sell_value():
    assert sell_value(1, 3) == 3 and sell_value(2, 3) == 5 and sell_value(3, 9) == 26
def test_buy_xp_levels_up():
    p = PlayerState(pid=0); p.level, p.xp, p.gold = 4, 0, 12
    buy_xp_to_next_level(p); assert p.level == 5 and p.gold == 4
def test_actions_never_make_gold_negative():
    rng = np.random.default_rng(0); pool = UnitPool(rng); p = PlayerState(pid=0); p.gold = 3
    buy_xp_to_next_level(p); roll_until(p, pool, floor=0); assert p.gold >= 0
def test_roll_respects_floor():
    rng = np.random.default_rng(1); pool = UnitPool(rng); p = PlayerState(pid=0); p.gold, p.level = 70, 6
    rolls = roll_until(p, pool, floor=50); assert rolls * ROLL_COST <= 70 - 50
def test_pool_conservation():
    rng = np.random.default_rng(2); pool = UnitPool(rng); ps = [PlayerState(pid=i) for i in range(8)]
    for p in ps: p.gold, p.level = 100, 7; roll_until(p, pool, floor=0)
    for c in range(1, 6):
        ids = [u.id for u in UNITS if u.cost == c]
        assert all(pool.remaining[i] + sum(p.copies[i] for p in ps) == POOL_SIZE[c] for i in ids)
def test_line_progress_reroll_full():
    p = PlayerState(pid=0); p.line = 0
    for uid in LINE_TARGETS[0]: p.copies[uid] = 9
    assert line_progress(p, 0) == 1.0
```
(리롤은 `gold - ROLL_COST >= floor`일 때만 수행. 리롤 중 타깃 구매는 골드를 floor 아래로 내릴 수 있다 — 그래서 테스트는 리롤 지출만 검사.)
- [ ] **Step 2:** `uv run pytest tests/test_player.py -q` → FAIL
- [ ] **Step 3:** 구현 (`interest`, `streak_bonus` 도 공개 함수로).
- [ ] **Step 4:** → PASS
- [ ] **Step 5:** 커밋 `feat: player economy, shop, unit pool`

---

### Task 3: 보드 파워·전투 [opus]

**Files:**
- Create: `src/tftrl/board.py`, `src/tftrl/combat.py`
- Test: `tests/test_board.py`, `tests/test_combat.py`

**Interfaces:**
- Consumes: Task 1, Task 2 (`PlayerState`, `LINE_TARGETS`).
- Produces:
  - `board_units(p) -> list[tuple[Unit,int]]`: 보유 기물 중 (unit, star)를 파워 내림차순, 라인 타깃 우선, 상위 `p.level`개.
  - `assign_items(units, items) -> list[list[Item]]`: 아이템을 이득(기물 기본파워 × FIT_BONUS) 최대인 기물에 그리디 배정, 기물당 최대 3.
  - `board_power(p) -> float`: spec §5.5 공식, 마지막에 `× p.power_noise`. 시너지 = `min(0.30, 0.05 × (보드 위 라인 타깃 기물 수 + 2×상징 보유))`. 전열 점수 = Σ(순수탱 1.5, CC탱 1.0, 브루저 0.75) × 별; 전열 계수 = `min(1.0, 0.7 + 0.15 × 전열점수)` (딜러 파워에만 적용). 증강: `×(1+Σpower_mult)`, 라인 타깃 기물에 `×(1+line_power_mult)`, 레벨 9면 `×(1+level9_power_mult)`. `p.loss_mode`면 최종 `× LOSS_STREAK_BOARD_MULT`.
  - `cc_reduction(p) -> float` = `min(0.25, 0.04 × Σ_CC탱커 star)` + `Σ enemy_mult` (상대 파워에 `×(1 - cc_reduction)`).
  - `combat.win_prob(pa:float, pb:float, k:float) -> float` = `pa^k/(pa^k+pb^k)` (k는 호출자가 전달; Lobby가 `win_k` 인자로 보관, 기본 `WIN_K`).
  - `combat.loss_damage(stage, p_win, p_lose, winner_level) -> int` = `STAGE_DAMAGE[stage] + max(1, round(winner_level × clip((p_win - p_lose)/p_win, 0, 1)))`.
  - `combat.resolve_pvp(a, b, stage, k, rng, ghost=False) -> int` (승자 pid 반환, 체력·연속·승리골드 갱신; ghost=True면 b의 상태 변경 없음). 패자 피해에 `damage_taken_mult` 적용.
  - `combat.resolve_pve(p, stage_round, k, rng) -> bool` (몬스터 파워 `PVE_POWER = {(1,2):3,(1,3):4,(1,4):5,(2,7):12,(3,7):22,(4,7):35,(5,7):50,(6,7):65}` (config에 추가), 승리 시 재료 1개(1-4는 2개), 패배 시 50% 확률 1개, 재료는 `sample_component`, 피해 없음).

- [ ] **Step 1: 실패 테스트**
```python
def test_win_prob_symmetric_and_k():
    assert win_prob(1, 1, 3) == 0.5 and win_prob(1.5, 1, 3) == pytest.approx(1.5**3/(1.5**3+1))
def test_loss_damage_scales_with_winner_level():
    assert loss_damage(2, 10, 0.1, 4) == 2 + 4 and loss_damage(2, 10, 9.99, 4) == 2 + 1
    assert loss_damage(4, 10, 5, 8) > loss_damage(4, 10, 5, 4)
def test_matching_item_beats_mismatched():
    p = make_player(line=1, carry_copies=9)            # AP 리롤, 캐리 3성 (헬퍼는 테스트 내 정의)
    p.items = [Item.AP_CARRY_ITEM]; a = board_power(p)
    p.items = [Item.AD_CARRY_ITEM]; b = board_power(p)
    assert a > b
def test_reroll_items_amplified_by_three_star():
    lo, hi = make_player(line=1, carry_copies=3), make_player(line=1, carry_copies=9)
    gain = lambda p: (board_power(with_items(p, [Item.AP_CARRY_ITEM]*2)) - board_power(p))
    assert gain(hi) > gain(lo)
def test_frontline_penalty():
    assert board_power(make_player_only_carries()) < board_power(make_player_carries_plus_tanks()) 
def test_loss_mode_halves():
    p = make_player(line=2, carry_copies=3); full = board_power(p); p.loss_mode = True
    assert board_power(p) == pytest.approx(full * 0.5)
def test_loss_damage_grows_with_stage():
    assert loss_damage(5, 10, 5, 7) > loss_damage(2, 10, 5, 7)
def test_ghost_does_not_hurt_original():
    ...  # resolve_pvp(a, b, ghost=True) 후 b.hp 불변
```
- [ ] **Step 2:** FAIL 확인 → **Step 3:** 구현 → **Step 4:** PASS
- [ ] **Step 5:** 커밋 `feat: board power and combat resolution`

---

### Task 4: 행동 인코딩·마스크 [opus]

**Files:**
- Create: `src/tftrl/actions.py`
- Test: `tests/test_actions.py`

**Interfaces:**
- Produces:
  - `ACTION_DIM = 96`; `Phase` (IntEnum `ROUND=0, AUGMENT=1, CRAFT=2, CAROUSEL=3`).
  - `RoundAction(level_up:bool, roll_mode:int(0..3), line:int(0..5), loss_mode:bool)`; `decode_round(a:int) -> RoundAction` / `encode_round(ra) -> int`: `a = level_up*48 + roll_mode*12 + line*2 + loss_mode`.
  - AUGMENT: 행동 0..2 = 제시된 증강 index. CRAFT: 0..5 = `list(Item).index(item)`, 6 = 보류. CAROUSEL: 0..2 = `Component` 순서(AD, AP, DEF).
  - `action_mask(phase, p, ctx) -> np.ndarray[96] bool`: ROUND — 레벨 9면 level_up=1 전부 False, 나머지 True. AUGMENT — 0..2 True. CRAFT — 보유 재료로 만들 수 있는 Item만 + 보류(6)는 항상 True. CAROUSEL — `ctx["carousel_left"]`에 남은 재료 종류만 True (남은 게 없으면 0 True로 두고 lobby가 "획득 없음" 처리).

- [ ] **Step 1: 실패 테스트**
```python
def test_round_codec_roundtrip():
    assert all(encode_round(decode_round(a)) == a for a in range(96))
def test_decode_example():
    assert decode_round(1*48 + 3*12 + 5*2 + 1) == RoundAction(True, 3, 5, True)
def test_level9_masks_levelup():
    p = PlayerState(pid=0); p.level = 9; m = action_mask(Phase.ROUND, p, {})
    assert not m[48:].any() and m[:48].all()
def test_craft_mask():
    p = PlayerState(pid=0); p.components = [Component.AD, Component.DEF]
    m = action_mask(Phase.CRAFT, p, {}); assert m[list(Item).index(Item.AD_BRUISER_ITEM)] and m[6] and m.sum() == 2
def test_every_phase_has_valid_action():
    p = PlayerState(pid=0)
    for ph, ctx in [(Phase.ROUND,{}),(Phase.AUGMENT,{}),(Phase.CRAFT,{}),(Phase.CAROUSEL,{"carousel_left":[]})]:
        assert action_mask(ph, p, ctx).any()
```
- [ ] **Step 2–4:** FAIL → 구현 → PASS
- [ ] **Step 5:** 커밋 `feat: action encoding and masks`

---

### Task 5: 로비·환경 [opus]

**Files:**
- Create: `src/tftrl/lobby.py`, `src/tftrl/bots.py`, `src/tftrl/env.py`
- Test: `tests/test_lobby.py`, `tests/test_env.py`, `tests/test_bots.py`

**Interfaces:**
- Consumes: Task 1–4.
- Produces:
  - 스케줄 `SCHEDULE: list[tuple[int,int,str]]` (stage, round, kind ∈ {"carousel","pve","pvp"}): 1-2~1-4 pve (1-1 없음); stage 2–7: x-1,x-2,x-3 pvp, x-4 carousel, x-5,x-6 pvp, x-7 pve (7-7 없음, 7-6이 마지막). 증강 라운드: (2,1),(3,2),(4,2) 의 라운드 시작 전. 판 시작 시 `sample_tier_pattern`으로 3라운드 등급을 정하고, 해당 라운드에는 로비 전원이 같은 등급의 증강 3개(플레이어별 독립 추첨, 보유 증강 제외)를 받는다.
  - `Policy` 프로토콜: `act(phase:Phase, p:PlayerState, ctx:dict, mask:np.ndarray, rng) -> int`.
  - `bots.RerollBot(dmg=None)`, `FourCostBot`, `HighValueBot`, `RandomBot`: spec §8 규칙. 공통: 캐리 유형 = 보유 AD/AP(재료+딜템) 많은 쪽(동률 AD); 증강 선택 = 자기 라인 태그 증강 > (고밸류: econ / 나머지: combat) 점수 최대 (리롤 뭉치는 리롤봇이 최우선); 조합 = 자기 캐리 유형 딜템 우선, 그다음 브루저템, 탱템, 불가하면 보류; 회전초밥 = 자기 캐리 유형 재료, 없으면 방어. 레벨 타이밍은 표준 곡선(spec §5.2) — 공통으로 2-1 L4, 2-5 L5 목표. Reroll — 3-2 L6, 스테이지≥3에서 50 초과 슬로우롤, 4-1 L7; FourCost — 3-2 L6, 3-5 L7, 이자 유지(리롤 없음), 4-2 L8 후 20까지 리롤(위험 상태면 4-1), 이후 50 초과 리롤; HighValue — 리롤 없이 최대 이자, 4-2 L8, 5-2 L9 도달 시 0까지 리롤. **위험 상태** = `hp ≤ 2 × (STAGE_DAMAGE[min(stage+1,7)] + 5)` → 세 봇 모두 리롤 기준 20, loss_mode 해제. loss_mode는 기본 False (연패는 에이전트만의 선택지 — 단 HighValueBot은 스테이지 2에서 loss_mode True: 고밸류 연패 운영의 기준선).
  - `DEFAULT_LOBBY = ["reroll","reroll","fourcost","fourcost","highvalue","highvalue","random"]`, `make_bots(names) -> list[Policy]`, `sample_random_lobby(rng) -> list[str]` (7자리를 {reroll, fourcost, highvalue}에서 균등 추출하되 50% 확률로 1자리를 random으로). `LOBBIES = {"default": DEFAULT_LOBBY, "reroll": ["reroll"]*6+["random"], "fourcost": [...], "highvalue": [...], "random": None}` (None = 매 판 `sample_random_lobby`).
  - `lobby.Lobby(policies: list[Policy|None], rng, win_k: float = WIN_K, bot_noise: float = 0.0)`: `bot_noise > 0`이면 판 시작 시 봇마다 `power_noise = exp(N(0, bot_noise))`. index 0이 `None`이면 외부(에이전트) 제어. 메서드 `next_decision() -> (Phase, ctx) | None` (에이전트 결정이 필요할 때까지 봇 결정·라운드 진행을 내부에서 처리; 에이전트가 탈락했거나 게임 종료면 None), `apply_agent_action(a:int)`, `placements() -> dict[pid,int]`, 이벤트 로그 `log: list[dict]` (에이전트의 매 결정: stage, round, phase, action, gold, hp, level, line, items, augments, board_power).
  - 라운드 처리 순서: 증강 제시(해당 라운드) → 수입 지급(`EARLY_INCOME`/`BASE_INCOME` + 이자 + 연속 보너스 + 증강 수입, 1-2부터) + 패시브 XP(1-3부터) → 무료 상점 구매 → CRAFT phase(재료 2개 이상인 동안 반복, 보류 시 중단) → ROUND 결정(레벨업 → 리롤) → 전투(pvp: 생존자 랜덤 매칭, 홀수면 마지막 1명은 랜덤 생존자 고스트와) → 탈락 처리. 회전초밥(x-4, 전투 없음): 재료 풀 = 생존자 수만큼 `sample_component`, 체력 오름차순(동률 랜덤)으로 선택.
  - 탈락 순위: 그 라운드에 탈락한 플레이어들은 현재 생존자 수 기준 하위 순위를 받고, 그 안에서는 라운드 시작 체력 낮은 쪽이 하위, 동률 랜덤. 7-6 종료 시 생존자는 체력 내림차순으로 1등부터.
  - `env.TFTEnv(reward:str="ranker", lobby:str="default", seed:int|None=None, win_k:float=WIN_K, bot_noise:float|None=None)` (`bot_noise` None이면 lobby=="random"일 때 `BOT_POWER_NOISE_SIGMA`, 아니면 0): `reset(seed=None) -> (obs: np.float32[OBS_DIM], info)`, `step(a) -> (obs, reward, terminated, truncated=False, info)`. `info["action_mask"]` (bool[96]) 항상 포함, 종료 시 `info["placement"]`, `info["episode_log"]`. 보상 = 종료 시 `REWARD_TABLES[reward][placement-1]`, 그 외 0. 마스크 밖 행동이 들어오면 `ValueError`.
  - `OBS_DIM` 상수와 `encode_obs(p, lobby, phase, ctx) -> np.ndarray`: spec §7.2 항목 (phase one-hot 4, stage/7, round/7, hp/100, gold/100, level/9, xp/80, streak/10, line one-hot 6, 라인별 progress 6, board_power/50, 캐리 2명 별/3, 전열 별 합/10, 재료 3 (/5), 완성템 6 (/3), 보유 증강 15 (값 = 등급 배율, 없으면 0), 제시 증강 3×15 one-hot + 제시 등급 one-hot 3 (AUGMENT phase 외엔 0), 무료 리롤 수/20, 질 수 있는 판 수 = hp/(STAGE_DAMAGE[stage]+5) /10, 다른 7명 체력 정렬/100, 생존자 수/8, 다른 플레이어 라인별 경합 수 6 (/7)).

- [ ] **Step 1: 실패 테스트**
```python
def test_random_rollouts_terminate_and_masks_valid():
    env = TFTEnv(seed=0)
    for ep in range(20):
        obs, info = env.reset(seed=ep); done = False; steps = 0
        while not done:
            m = info["action_mask"]; assert m.any(); assert obs.shape == (OBS_DIM,)
            a = int(np.random.default_rng(ep*1000+steps).choice(np.flatnonzero(m)))
            obs, r, done, _, info = env.step(a); steps += 1
        assert 1 <= info["placement"] <= 8 and steps < 200
        assert r == REWARD_TABLES["ranker"][info["placement"] - 1]
def test_reproducible_with_seed():
    def run(seed):
        env = TFTEnv(seed=seed); obs, info = env.reset(seed=seed); done=False; rs=[]
        while not done:
            obs, r, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0])); rs.append(r)
        return info["placement"], len(rs)
    assert run(7) == run(7)
def test_simultaneous_elimination_ranks():   # Lobby에 체력을 직접 세팅해 같은 라운드 2명 탈락 유도
    ...  # 시작 체력 3인 플레이어가 시작 체력 5인 플레이어보다 낮은 순위
def test_game_ends_at_final_round():          # 모든 플레이어 체력을 크게 세팅 → 7-6 후 종료, 순위 = 체력 내림차순
    ...
def test_odd_players_ghost():                 # 생존자 5명 → 전투 후 고스트 원본 체력 변화는 자기 실제 전투에서만
    ...
def test_bots_only_choose_masked_actions():
    ...  # 8명 모두 봇인 Lobby 100판, 모든 봇 행동이 마스크 안
def test_no_stage1_carousel_and_level4_at_2_1():
    ...  # SCHEDULE에 (1,1)이 없음; XP를 사지 않은 플레이어 기준: 1-4 종료 후 레벨 3·XP 2, 2-1 시작 시 XP 4, XP 1회 구매로 레벨 4
def test_lobby_wide_augment_tier():
    ...  # 같은 증강 라운드에 8명이 받은 제시 증강의 등급이 모두 같음
def test_random_lobby_varies():
    ...  # TFTEnv(lobby="random") reset 20번 중 봇 구성이 2종류 이상, 봇 power_noise != 1.0
def test_invalid_action_raises():
    env = TFTEnv(seed=0); _, info = env.reset(seed=0)
    bad = int(np.flatnonzero(~info["action_mask"])[0]) if (~info["action_mask"]).any() else None
    if bad is not None:
        with pytest.raises(ValueError): env.step(bad)
```
- [ ] **Step 2–4:** FAIL → 구현 → PASS (`uv run pytest -q` 전체)
- [ ] **Step 5:** 커밋 `feat: 8-player lobby, rule bots, TFTEnv`

---

### Task 6: 밸런스 검증 [opus] — 게이트

**Files:**
- Create: `scripts/balance_check.py`, `src/tftrl/stats.py`, `tests/test_stats.py`
- Modify: `src/tftrl/config.py`, `src/tftrl/augments.py` (수치만)
- Output: `results/balance_report.md`

**Interfaces:**
- Produces: `stats.mean_ci(values, conf=0.95) -> (mean, half_width)` (t 임계값 표 하드코딩 df 1–30, 그 이상 1.96); `balance_check.py --games 2000 --seed 0`.

- [ ] **Step 1:** `test_stats.py`: `mean_ci([1,2,3,4,5])` → mean 3.0, half-width `2.776*np.std([1..5],ddof=1)/sqrt(5)`.
- [ ] **Step 2:** `balance_check.py --games 2000 --seed 0 [--win-k 3]`가 8명 전원 봇(`["reroll","reroll","fourcost","fourcost","highvalue","highvalue","random","random"]`) 실행 → `results/balance_report.md`에 표로 출력:
  1. 봇 유형별 평균 등수±CI
  2. 증강별(강제 부여, 골드 등급 고정) 평균 등수, 등급별(실버/골드/프리즘 강제) 평균 등수
  3. 조건별 최적 라인: 리롤도우미+AP딜템2 강제 → 리롤봇 vs 4코봇; 이자확장+재료0 → 고밸류/4코 vs 리롤; 리롤뭉치 강제 → 리롤봇 vs 고밸류봇
  4. 순위별 탈락 라운드 중앙값 vs 실제(8등 5-1, 5등 5-5, 4등 6-1, 우승 6-5) 및 6-2~7-1 사이 종료 비율
  5. 봇 유형별 라운드별 평균 레벨 vs 표준 곡선(2-1 L4, 2-5 L5, 3-2 L6, 3-5 L7, 4-2 L8, 5-2 L9)
  6. 파워 비율 구간(1.0–1.2, 1.2–1.5, 1.5–2, 2+)별 실제 승률 vs 이론값
  7. 한 판 평균 실행 시간
  그리고 `--win-k 2`, `--win-k 4`로 1·4를 다시 돌린 요약 표(k 민감도).
- [ ] **Step 3:** 실행. 기준: 라인 봇 3종 평균 등수 각각 ∈ [3.5, 5.5]; 조건별 최적 라인이 서로 다름; 경제 증강 평균 등수 차이 ≤ 0.5; 탈락 라운드 중앙값이 실제와 스테이지 1 이내(목표치, 게이트는 아님 — 벗어나면 `WIN_K`·`PVE_POWER`·피해 수치로 조정 시도).
- [ ] **Step 4:** 미달이면 config/augment 수치만 조정 후 재실행 (구조 변경 금지: 라인 6, 역할 6, 증강 15종 성격과 등급 배율 구조, 1 XP=1골드, 실제 TFT 경제 수치 유지 — 조정 대상은 `COST_POWER`, `REROLL_3STAR_BONUS`, `FIT_BONUS`, 시너지·전열 계수, `PVE_POWER`, 증강 기준치). 조정 이력을 리포트에 기록. **최대 반복 6회**. 그래도 미달이고 원인이 리롤 라인 약화면 `SHOP_DILUTION_ENABLED=False`로 한 번 더 확인하고 어느 쪽을 쓸지 리포트에 근거와 함께 기록. 그 후 가장 근접한 설정으로 확정하고 미달 사항 명시.
- [ ] **Step 5:** `uv run pytest -q` 전체 PASS 확인(수치 변경이 Task 1 테스트를 깨면 테스트의 기대값도 spec 범위 내에서 갱신하고 이유 기록).
- [ ] **Step 6:** 커밋 `chore: balance tuning + report`

---

### Task 7: 벡터 환경·속도 측정 [opus]

**Files:**
- Create: `src/tftrl/vec_env.py`, `scripts/benchmark_env.py`
- Test: `tests/test_vec_env.py`

**Interfaces:**
- Produces: `SubprocVecEnv(n_envs:int, env_kwargs:dict, base_seed:int)` (multiprocessing `spawn`, Windows 호환) — `reset() -> (obs[n,OBS_DIM], masks[n,96])`, `step(actions[n]) -> (obs, masks, rewards[n], dones[n], infos:list[dict])` (끝난 env는 자동 reset, 종료 info에 `placement`, `episode_log`), `close()`. `n_envs=1`이면 같은 인터페이스의 in-process 구현 `DummyVecEnv`.
- [ ] **Step 1:** 테스트: `DummyVecEnv`/`SubprocVecEnv(n=4)` 모양 검사, 무작위 행동 500스텝 동안 에피소드가 ≥1회 끝나고 placement가 1–8.
- [ ] **Step 2–4:** FAIL → 구현 → PASS
- [ ] **Step 5:** `uv run python scripts/benchmark_env.py --n-envs 1 4 8 12` → 초당 에이전트 스텝 표를 `results/benchmark.md`에 저장. 여기서 학습 1회 스텝 예산을 정한다: **학습 1회 ≤ 15분**이 되도록 `TOTAL_STEPS` 권장값을 리포트에 적는다.
- [ ] **Step 6:** 커밋 `feat: subprocess vec env + benchmark`

---

### Task 8: 네트워크·DQN [opus] (Task 7 이후, Task 9와 병렬 가능)

**Files:**
- Create: `src/tftrl/agents/__init__.py`, `src/tftrl/agents/networks.py`, `src/tftrl/agents/dqn.py`
- Test: `tests/test_dqn.py`

**Interfaces:**
- Produces:
  - `networks.MLP(in_dim, out_dim, hidden=(256,256))`; `masked_logits(x, mask) -> x.masked_fill(~mask, -1e9)`.
  - `DQNConfig` dataclass: `lr=1e-4, gamma=0.995, buffer_size=200_000, batch_size=256, learning_starts=10_000, train_every=4, target_update=2_000, eps_start=1.0, eps_end=0.05, eps_decay_frac=0.3, total_steps, device="cuda"`.
  - `DQNAgent(obs_dim, n_actions, cfg)`: `act(obs[n], mask[n], greedy=False) -> np.ndarray[n]`, `update() -> dict(loss=..)`, `save(path)`, `load(path)`, `learn(vec_env, logger) -> None`. Double DQN 타깃: `a* = argmax_masked Q_online(s')`, `y = r + γ(1-d) Q_target(s', a*)`; 리플레이에 next_mask 저장. Huber 손실, grad clip 10.
- [ ] **Step 1:** 테스트 `test_dqn_learns_bandit`: 상태 고정(obs=0), 행동 3개 마스크 유효, 행동 2만 보상 +1 즉시 종료하는 토이 벡터 env(테스트 파일 내 정의, 같은 인터페이스) → 5,000스텝 후 greedy 행동이 2. `test_dqn_respects_mask`: 마스크 밖 행동은 greedy·탐색 모두 선택 안 됨(1,000회 샘플).
- [ ] **Step 2–4:** FAIL → 구현 → PASS
- [ ] **Step 5:** 커밋 `feat: double DQN with action masking`

---

### Task 9: PPO [opus] (Task 7 이후, Task 8과 병렬 가능)

**Files:**
- Create: `src/tftrl/agents/ppo.py`
- Test: `tests/test_ppo.py`

**Interfaces:**
- Consumes: `networks.MLP`, `masked_logits` (Task 8 — 병렬 시 Task 8 워커가 networks.py를 먼저 커밋; PPO 워커는 networks.py를 수정하지 않는다).
- Produces: `PPOConfig`: `lr=3e-4, gamma=0.995, gae_lambda=0.95, n_steps=256 (env당), epochs=4, minibatch=512, clip=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, total_steps, device="cuda"`. `PPOAgent(obs_dim, n_actions, cfg)`: 공유 트렁크 + policy/value 헤드, `act(obs, mask, greedy=False) -> (actions, logp, value)`, `learn(vec_env, logger)`, `save/load`. 마스크는 롤아웃 버퍼에 저장해 업데이트 시 같은 마스크로 logp·엔트로피 계산. advantage 정규화.
- [ ] **Step 1:** 테스트 `test_ppo_learns_bandit` (Task 8과 같은 토이 env, 20,000스텝 후 greedy=2), `test_ppo_mask_zero_prob` (마스크 밖 행동 확률 < 1e-6).
- [ ] **Step 2–4:** FAIL → 구현 → PASS
- [ ] **Step 5:** 커밋 `feat: PPO with action masking`

---

### Task 10: 학습·평가 스크립트 [opus]

**Files:**
- Create: `scripts/train.py`, `scripts/evaluate.py`, `src/tftrl/logging_utils.py`
- Test: `tests/test_scripts_smoke.py`

**Interfaces:**
- `train.py --algo {dqn,ppo} --seed N --reward {ranker,symmetric,ranker_centered} --lobby {default,random} --total-steps S --n-envs 8 [--lr X] [--ent-coef X] [--eps-decay-frac X] [--win-k X] --out runs/<name>` (중간 평가는 항상 default 로비): 저장물 `config.json`, `train_log.csv` (열: `step, episodes, mean_placement_100, top4_rate_100, loss, eps_or_entropy, wall_time`), `model.pt`, 학습 중 `step` 10% 간격 체크포인트로 빠른 평가(200판) `eval_curve.csv` (`step, mean_placement, top4, win, bot2`).
- `evaluate.py --policy {runs/<name>/model.pt | bot:<name>} --lobby {default,reroll,fourcost,highvalue} --games 1000 --seed 12345 --out results/eval/<tag>.csv`: 게임당 1행 (`placement, reward_ranker, augments(;구분), aug_tiers(예: "1-0-1"), aug_tier_sum, got_free_reroll_aug, aug_econ_sum, aug_combat_sum (등급 반영 값), final_line, final_dmg, last_pivot_round, n_loss_mode_rounds, early_power_pct (2-1 시점 로비 내 보드파워 백분위), items_ad, items_ap, items_def_based, final_level, level_at_4_1`) + `<tag>_decisions.csv` (에이전트 결정 로그 전체). 로비 변형은 Task 5의 `LOBBIES`.
- [ ] **Step 1:** 스모크 테스트: `train.py --algo ppo --total-steps 2048 --n-envs 2` 와 dqn 동일 → 파일 생성 확인; `evaluate.py --policy bot:reroll --games 5` → 5행.
- [ ] **Step 2–4:** FAIL → 구현 → PASS
- [ ] **Step 5:** 짧은 실학습 확인: PPO `--total-steps` = Task 7 권장값의 20%로 1회 → `eval_curve.csv`의 mean_placement가 첫 체크포인트보다 개선되는지 보고 (개선 없으면 원인 분석 보고, 이것이 Task 11의 진입 조건).
- [ ] **Step 6:** 커밋 `feat: train/evaluate scripts`

---

### Task 11b: 메타 반영 봇 + 재밸런스 + 2차 파일럿 [opus] (1차 파일럿 결과에 따른 추가, spec §10.0)

**Files:**
- Modify: `src/tftrl/bots.py` (`FastHighValueBot`, 이름 `"fasthv"`, `LOBBIES`, `sample_random_lobby`), `src/tftrl/config.py`(밸런스 수치), `scripts/balance_check.py`(새 로비·기준), `tests/test_bots.py`, `results/balance_report.md`
- Create: `results/pilot2.md`

- [ ] **Step 1:** `runs/pilot_eval/ppo_3m_decisions.csv`·`ppo_3m.csv`(1차 PPO 정책 1000판 로그)에서 라인·라운드별 레벨·리롤 모드·증강 선택 통계를 뽑아 `FastHighValueBot` 규칙으로 옮긴다(예: 고밸류 라인, AD/AP는 공통 규칙, 4-1 L8, 5-1 이후 L9, 리롤 모드 분포를 라운드 구간별 결정 규칙으로). 테스트: 마스크 내 행동만, 4-1 레벨 8 도달 비율 ≥ 40%(100판).
- [ ] **Step 2:** 새 `DEFAULT_LOBBY` = `["reroll","reroll","fourcost","fourcost","highvalue","fasthv","fasthv"]` (랜덤봇 제외 — 지배 전략을 두 명이 쓰는 메타). `sample_random_lobby`는 {reroll, fourcost, highvalue, fasthv}에서 균등 추출(랜덤봇 50% 1자리 유지). 로비 변형 `LOBBIES["fasthv"]` = fasthv 6 + random 1 추가.
- [ ] **Step 3:** 밸런스 재검증 — balance_check 로비 = 새 DEFAULT_LOBBY + 에이전트 자리에 각 봇 유형을 번갈아(유형당 같은 판 수). 새 게이트: 규칙 봇 4종(reroll, fourcost, highvalue, fasthv) 평균 등수가 모두 **[4.0, 5.0]** 안이고 최고–최저 차이 ≤ 0.6. 조정 가능 대상은 Task 6과 동일(경제 실제 수치 유지), 최대 6회. 조건별 최적 라인 표도 다시 낸다. 결과를 `results/balance_report.md`에 "2차 밸런스(메타 반영)" 절로 추가(1차 내용은 유지).
- [ ] **Step 4:** `uv run pytest -q` 전체 통과 → 커밋 `feat: meta bot (fast high-value) + rebalance` → push.
- [ ] **Step 5:** 2차 파일럿: PPO 3M, DQN 3M (seed 0, n_envs 8, default 로비)를 동시에 실행 → 1000판 평가(새 default 로비) + 봇 5종 기준선 + 1차 파일럿과 같은 행동 요약 표(라인 분포, 연패, 4-1 레벨, 리롤 뭉치 시 리롤 라인 비율, 증강 등급별 등수, 다른 플레이어 경합 수에 따른 라인 선택). `results/pilot2.md`에 1차 대비 비교와 판정("단일 라인 ≤ 70%인가, 조건부 행동이 생겼나")을 적고 커밋·push. 판정이 나빠도 본 실험으로 진행하며, 결과를 그대로 보고한다.

### Task 11c: 보드 파워 v3 + 재밸런스 + 3차 파일럿 [opus] (spec §10.0b)

**Files:**
- Modify: `src/tftrl/board.py` (`board_power` v3), `src/tftrl/config.py`, `tests/test_board.py`, 필요한 다른 테스트 기대값, `results/balance_report.md` ("3차 밸런스(보드 파워 v3)" 절 추가)
- Create: `results/pilot3.md`

- [ ] **Step 1: 실패 테스트** (`tests/test_board.py`에 추가, 기존 v2 전제 테스트는 v3에 맞게 갱신):
  - `test_level_does_not_add_power`: 같은 기물·아이템·증강에서 레벨만 7→9로 바꿔도 `board_power` 동일.
  - `test_completed_reroll_strong_at_level7`: 리롤 라인 캐리 3성 + 딱 맞는 아이템 3개 + 전열 2성, L7 파워 ≥ 4코 라인 캐리 2성 + 딱 맞는 아이템 3개 + 전열 2성, L8 파워 × 0.9.
  - `test_item_mismatch_penalty`: 같은 보드에서 캐리 아이템이 전부 "안 맞음"이면 "딱 맞음" 대비 파워 ≤ 0.6배.
  - `test_unfinished_line_weak`: 리롤 라인 캐리 1성(사본 1–2)이면 3성 대비 ≤ 0.35배.
  - `test_highvalue_ceiling`: 고밸류 완성(5코 캐리 2성 + 딱 맞는 아이템 3) 파워 > 완성 리롤 파워.
  - `test_filler_capped`: 덱 밖 기물을 아무리 많이 가져도 보조 기물 항 ≤ 설정 상한.
- [ ] **Step 2:** 실패 확인 → **Step 3:** `board_power` v3 구현 (spec §10.0b 공식; CC 탱커 상대 파워 감소·loss_mode ×0.5·`power_noise`·증강 효과는 유지) → **Step 4:** `uv run pytest -q` 전체 통과.
- [ ] **Step 5:** 밸런스 재검증 (Task 11b의 새 DEFAULT_LOBBY와 게이트 그대로: 봇 4종 평균 등수 [4.0, 5.0], 최고–최저 ≤ 0.6, 최대 6회). 조건별 최적 라인 표 필수 — **서로 다른 조건에서 서로 다른 라인이 최적**이어야 함(최소 3개 라인이 각각 한 조건 이상에서 최적이 되는 것이 목표). 게임 길이·k 민감도도 다시 낸다. 커밋 `feat: board power v3 (no unit-count power) + rebalance` → push.
- [ ] **Step 6:** 3차 파일럿: PPO 3M, DQN 3M (seed 0, n_envs 8, 새 default 로비) 동시 실행 → 1000판 평가 + 봇 기준선 + pilot2와 같은 행동 요약 표 + **조건별 라인 선택표**(보유 재료 AD/AP 비율, 리롤 도우미/리롤 뭉치/이자 확장 보유 여부, 다른 플레이어 경합 수별 최종 라인 분포). `results/pilot3.md`에 1·2차 대비 판정을 적고 커밋·push.

### Task 11: 실험 실행·감시 [opus]

**Files:**
- Create: `scripts/run_experiments.ps1`, `results/experiments.md`

**실험 목록** (보드 파워 v3 환경, 커밋 c178099 이후; `TOTAL_STEPS` = 4,000,000 — 3차 파일럿에서 DQN이 3M에도 개선 중; 동시 실행 4개, 각 n_envs=8, run당 약 1시간; 로비는 Task 11b의 DEFAULT_LOBBY):
| 그룹 | 실행 | 수 |
|---|---|---|
| main | dqn·ppo × seed 0–4, ranker | 10 |
| reward | **dqn** × seed 0–4, symmetric (3차 파일럿에서 조건부 행동·연패를 쓰는 알고리즘) | 5 |
| lobby-gen | dqn × seed 0–2, `--lobby random` | 3 |
| hp-min (필수) | **ppo ent_coef {0.03, 0.05}** × seed 0–2 (0.01은 main 재사용; 3차 파일럿 PPO 단일 전략 붕괴 대응); dqn eps_decay_frac 0.1 × seed 0–2 (0.3은 main 재사용) | 9 |
| hp-extra (시간 남으면) | ppo lr {1e-4, 1e-3} × seed 0–2; dqn lr 3e-4 × seed 0–2; dqn ranker_centered × seed 0–4 | 14 |

- [ ] **Step 1:** `run_experiments.ps1 -Group main|reward|hp-min|hp-extra` — 큐에서 최대 동시 N개(`-Parallel 4`) 실행, 각 run 로그를 `runs/<group>_<algo>_<seed>_<tag>/`에.
- [ ] **Step 2:** main → reward → lobby-gen → hp-min 순서로 실행. 각 그룹 끝나면 모든 run에 대해 `evaluate.py`(기본 로비 1000판), main의 최고 알고리즘 5 seeds와 lobby-gen 3 seeds는 로비 변형 3종도 평가. 봇 기준선 4종도 `bot:<name>`으로 1000판 평가.
- [ ] **Step 3:** `results/experiments.md`에 실행 목록, 소요 시간, 실패/재시도 기록. 12/7 23:00까지 hp-extra를 시작 못 하면 생략하고 기록.
- [ ] **Step 4:** 최고 seed 모델들을 `models/`에 복사(`<algo>_<reward>_seed<k>.pt`, 크기 확인 < 50MB 합계). 커밋 `exp: training results and models` (runs/ 는 커밋하지 않음; results/ csv·md는 커밋).

---

### Task 12: 분석·그래프 [opus]

**Files:**
- Create: `scripts/analyze.py`, `figures/*.png`, `results/summary.md`

- [ ] **Step 1:** `analyze.py`가 생성 (모두 시드 평균 ± 95% CI, `stats.mean_ci` 사용):
  1. `fig_learning_curves.png` — eval_curve의 mean_placement vs step, DQN vs PPO
  2. `fig_main_bars.png` + 표 — 평균 등수/4등 이내/1등/7·8등 비율: DQN, PPO, 봇 4종
  3. `fig_reward_ablation.png` — ranker vs symmetric: 순위 분포 히스토그램, 7·8등 비율, loss_mode 사용률
  4. `fig_hparams.png` — 하이퍼파라미터별 최종 평균 등수
  5. `tab_lobby_variants` — 로비 변형별 평균 등수: 기본 로비 학습 vs 랜덤 로비 학습(lobby-gen)
  6. 행동 분석: `fig_line_by_augment.png` (aug_econ_sum·aug_combat_sum 3분위별 최종 라인 분포), `fig_tier_pattern.png` (aug_tier_sum별 순위 분포와 loss_mode·올인 리롤 빈도 — "고점 판 1등 / 망한 판 6등" 검증), `fig_free_reroll_line.png` (리롤 뭉치 보유 여부별 리롤 라인 선택률: 에이전트 vs 봇), `fig_dmg_by_items.png` (items_ad−items_ap 대비 AD/AP 선택 비율), `fig_commit_round.png` (last_pivot_round 히스토그램, 라인별), `fig_lossstreak_by_early_power.png` (early_power 4분위별 loss_mode 라운드 수와 평균 등수), `fig_level_timeline.png` (라운드별 평균 레벨: 에이전트 vs 봇, 표준 곡선 오버레이)
- [ ] **Step 2:** `results/summary.md`: 각 그림의 핵심 수치와 해석 초안(한국어). "적응을 배웠는가"에 대한 판정과 근거, 한계.
- [ ] **Step 3:** 커밋 `analysis: figures and summary`

---

### Task 13: 관련 연구·수치 근거 정리 [sonnet] (언제든 병렬 가능)

**Files:**
- Create: `docs/related_work.md`
- Read: `docs/research/r1~r4_*.md` (이미 조사된 TFT 수치·선행 사례 — 다시 조사하지 말고 인용)

- [ ] **Step 1:** 정리 (출처 URL 포함, 한국어): (a) DQN(Mnih 2015), Double DQN(van Hasselt 2016), PPO(Schulman 2017), invalid action masking(Huang & Ontañón 2020) 핵심 요약과 본 프로젝트 적용점 — 이 부분만 새로 조사; (b) 오토배틀러/TFT 대상 RL·AI 선행 사례(r4 기반: TFTMuZeroAgent, 하스스톤 전장 PPO 등) — 무엇을 추상화했나 / 우리와 차이; (c) 시뮬레이터 수치 근거 표(r1·r2·r3 기반, 기준 세트 명시); (d) 추상화 비율 표(기물 종류 6 vs 10~22, 풀 총량, 최대 레벨 9 vs 10, 합성 없음)와 가정 목록(재료 3:2:3, 증강 등급 패턴 비공개 부분, 연승 보너스 출처 충돌).
- [ ] **Step 2:** 커밋 `docs: related work and mechanic sources`

---

### Task 14: README [haiku] (Task 11 이후)

**Files:**
- Create/Modify: `README.md`

- [ ] **Step 1:** 섹션: 프로젝트 소개(1문단) / 설치 (`uv sync`) / 테스트 (`uv run pytest`) / 밸런스 검증·학습·평가·분석 명령(Task 6, 10, 11, 12의 실제 CLI 그대로) / 학습된 모델 (`models/` 및 GitHub Release 링크) / 결과 요약(그림 3개 임베드) / 보고서 링크(`report/report.pptx`) / 디렉터리 구조.
- [ ] **Step 2:** README에 적힌 명령 중 `uv run pytest -q`와 `evaluate.py --policy models/<best>.pt --games 20`을 실제 실행해 동작 확인.
- [ ] **Step 3:** 모델 Release: `gh release create v1.0 models/*.pt --title "Trained models" --notes "..."` → README 링크 갱신. 커밋 `docs: README` 후 `git push`.

---

### Task 15: PPT 보고서 [opus] (Task 12, 13 이후)

**Files:**
- Create: `scripts/make_report.py`, `report/report.pptx`

- [ ] **Step 1:** `python-pptx`로 생성. 슬라이드 순서(핸드아웃 순서): 1 표지(학번/이름 자리 `[학번 / 이름]` + GitHub URL) / 2 주제·목표 / 3–5 환경(로비 구조, 기물 6역할·아이템·증강·등급, 보드 파워·전투 공식, 실제 TFT 수치 근거와 추상화 비율 표, 밸런스 검증 결과 — 게임 길이·레벨 곡선·k 민감도) / 6 state·action·reward / 7 알고리즘·하이퍼파라미터 표 / 8 실험 셋업·평가 지표 / 9–14 결과(그림 Task 12) / 15 토의·한계·개선(spec §10.1의 가정·향후 과제 목록) / 16 참고문헌(Task 13). 각 결과 슬라이드에 해석 문장 2–3개(`results/summary.md` 기반).
- [ ] **Step 2:** 생성 후 슬라이드 수·이미지 삽입 확인(파이썬으로 열어 shape 수 출력).
- [ ] **Step 3:** 커밋 `docs: final report pptx` → `git push`.

---

## 의존성·병렬 실행 요약 (오케스트레이터용)

```
T0 → T1 → T2 → T3 → T4 → T5 → T6(게이트) → T7 → {T8, T9} → T10 → T11 → T12 → T15
T13 : T0 이후 언제든 (병렬)
T14 : T11 이후 (T12와 병렬 가능, 결과 그림은 T12 후 갱신)
```
- T1–T5는 같은 파일 계열을 순서대로 쌓으므로 순차. 속도를 위해 **T1–T5를 opus 워커 1명이 연속 수행**해도 된다(태스크별 커밋 유지).
- 각 워커 보고 후 오케스트레이터가 테스트 결과·커밋을 확인하고 다음 워커를 띄운다. 문제는 같은 워커에 `send`로 되돌린다.
- 일정 목표: 12/5 밤까지 T6 완료, 12/6 T7–T10, 12/7 T11, 12/8 T12(+T14), 12/9 T15·제출.
