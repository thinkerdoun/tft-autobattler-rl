# TFT식 8인 로비 오토배틀러 — DQN · PPO 강화학습 에이전트

강화학습개론 최종 프로젝트 (서강대, 1인). 저장소: https://github.com/thinkerdoun/tft-autobattler-rl

> **상태: 완료.** 본 실험(41개 run, 1000판 평가), 행동 분석, 리플레이 뷰어, 보고서가 끝났다. 학습된 모델은 [GitHub Release v1.0](https://github.com/thinkerdoun/tft-autobattler-rl/releases/tag/v1.0)에 있다.

**결과 한눈에** (기본 로비 1000판, 평균 등수, 낮을수록 좋음, 시드 5)

| | DQN | PPO | 최강 봇(빠른고밸류봇) |
|---|---|---|---|
| v1 환경 | **3.551 ± 0.240** | 3.962 ± 0.631 | 4.027 ± 0.155 |
| v2.1 환경 (감사 결함 6개 수정) | 3.91 ± 0.19 | 4.10 ± 0.30 | 4.36 (판 단위 값, CI 없음) |

v2.1에서 가장 강한 봇은 적응형 봇 rv2(4.31)다.

- DQN은 가장 강한 봇보다 평균 등수가 좋다(v1: 같은 판 짝지은 차이 −0.48 ± 0.24등, 5/5 시드). v2.1에서도 5/5 시드지만 v2 재학습에서는 검출되지 않아 **경계**다(§7.6).
- PPO는 한 라인에 고정되어 봇과 구별되지 않는다. DQN과 PPO의 차이도 이 시드 수로는 검출되지 않는다(p = 0.15).
- 환경 v2.1 재실험과 학습 정책끼리 대결은 §7.6, 전체 슬라이드는 [`report/report.pptx`](report/report.pptx)다.

**읽는 순서:** 실행은 §3 설치 → §5.7 재현 순서, 모델은 §8, 결과는 §7이다.

## 1. 프로젝트 소개

TFT식 오토배틀러에서 운영 의사결정만 추려 **8인 로비 시뮬레이터**를 직접 설계했다.

- 구현한 요소: 상점, 라운드 진행, 증강, 아이템, 보드 파워, 전투 승률, 연패, 순위 보상(숫자 모델)
- 한 판: 라운드마다 복합 결정 1번(행동 96개)
- 에이전트 1명 대 규칙 기반 봇 7명. DQN과 PPO는 PyTorch로 직접 구현했다.

연구 질문은 다음과 같다. 에이전트가 증강·아이템·경합 상황에 맞춰 운영(리롤 / 4코 / 9레벨 고밸류 라인, AD·AP 선택, 레벨업·리롤 타이밍, 연패)을 **스스로 바꾸도록 학습하는가**, 그리고 고정 전략 규칙 봇보다 나은가?

## 2. 핵심 설계 요약

### 관측 공간 (115차원)

수동으로 스케일을 맞춘 115차원 실수 벡터(`src/tftrl/env.py`, `OBS_DIM = 115`)다.

| 구간 | 차원 | 내용 |
|---|---:|---|
| 진행 상태 | 6 | phase one-hot(4), 스테이지(1), 라운드(1) |
| 플레이어 경제·체력 | 5 | 체력, 골드, 레벨, XP, 연승·연패 |
| 덱·보드 상태 | 16 | 주력 라인 one-hot(6), 라인별 진행도(6), 보드 파워(1), 캐리 별 수준(2), 전열 별 합(1) |
| 아이템·증강·기타 | 74 | 재료(3), 완성템(6), 보유 증강(15, 등급 배율), 제시 증강 3칸(45) + 등급 one-hot(3), 무료 리롤(1), 예상 잔여 패배 횟수(1) |
| 로비·경합 | 14 | 다른 7명 체력(정렬, 7), 생존자 수(1), 라인별 경합 수(6) |

상대 보드 파워·골드·레벨, 공유 풀 잔량, 라운드 종류 one-hot은 관측에 포함하지 않았다.

### 행동 공간 (96개)

| 구성 요소 | 선택지 | 개수 |
|---|---|---|
| 레벨업 | 안 함 / 다음 레벨까지 XP 구매 | 2 |
| 리롤 기준 | 안 함 / 50 초과분만(슬로우롤) / 20까지 / 0까지(올인) | 4 |
| 주력 라인 × 캐리 유형 | 리롤·4코·고밸류 × AD·AP | 6 |
| 보드 운용 | 전력 / 연패 | 2 |

레벨업 2 × 리롤 기준 4 × 라인·캐리 6 × 보드 운용 2 = 96이다. 증강 선택, 아이템 조합, 회전초밥 선택은 phase별 행동 마스크로 처리한다.

### 행동이 실제로 하는 일 (나머지는 자동)

| 항목 | 동작 |
|---|---|
| 라인 × 캐리 | 자동 구매 대상과 캐리 2명을 정한다. 목표 사본 미만인 라인 타깃 → 보드가 덜 찼으면 가장 비싼 새 기물 순으로 자동 구매한다 |
| 벤치 | 없다. 보유 기물 종류가 레벨(칸 수)을 넘으면 약한 비타깃 기물부터 자동 판매한다 → 라인을 바꾸면 이전 라인 기물이 팔린다 |
| 아이템 | 매 전투 자동 재배정한다(피벗해도 아이템 손실 없음). 라인 라벨이 그 라운드 전투 파워를 바로 정한다 |
| 별(3성) | 보유 사본 수로 정해진다(공유 풀에서 차감). 따로 합성 행동은 없다 |
| 무료 리롤(리롤 뭉치) | 리롤 모드를 켠 첫 라운드에 모두 소진된다 |
| 연패 운영 | 그 라운드 보드 파워 ×0.5. PvE 라운드에도 적용되지만 PvE에서는 연승·연패와 체력이 바뀌지 않아 손해만 있다(분석은 PvP 라운드만 센다) |

### TFT 용어 (짧은 표)

| 용어 | 뜻 |
|---|---|
| 증강 | 2-1·3-2·4-2에 3개 중 1개를 고르는 영구 효과 |
| 덱 라인 · 캐리 | 노리는 조합과 아이템을 몰아줄 주력 딜러. 리롤(저코스트 3성) · 4코(4코스트 2성) · 고밸류(9레벨 5코스트) |
| 리롤 · 슬로우롤 · 롤다운 | 2골드로 상점 새로 뽑기 · 50골드 이자를 지키며 초과분만 리롤 · 목표 골드까지 한 번에 리롤 |
| 연승 · 연패 | 연속 승패 보너스 골드. 연패 운영 = 일부러 져서 보너스와 회전초밥 우선권을 얻는 운영 |
| 회전초밥 | x-4 공동 선택 라운드, 체력 낮은 순으로 고른다 |
| 순방 · LP | 4등 이내 · 랭크 점수 |

보고서 슬라이드 3에 더 긴 용어집이 있다.

### 기물 · 아이템 · 증강

| 구분 | 내용 |
|---|---|
| 기물 | 30종(코스트 1–5). 역할 6종: AD 캐리, AP 캐리, AD 브루저, AP 브루저, 순수 탱커, CC 탱커 |
| 아이템 | 재료 3종(AD·AP·방어) → 완성템 6종: AD 캐리템, AP 캐리템, 혼합템, AD 브루저템, AP 브루저템, 탱템 |
| 증강 | 15종 × 등급 3(실버 ×0.7 / 골드 ×1.2 / 프리즘 ×1.9). 2-1·3-2·4-2에 3개가 제시되고 1개를 고른다 |

### 보드 파워 v3

기물 수(레벨)를 파워에 넣지 않았다. 레벨은 상점에서 높은 코스트 기물이 나올 확률에만 영향을 준다.

| 항목 | 계산 |
|---|---|
| 보드 파워 | 캐리 파워 × 전열 계수 × 시너지 계수 × 증강 배율 + 보조 기물 항(상한 있음) |
| 아이템 배율 | 장착 아이템마다 곱한다. 딱 맞음 ×1.4 / 부분 궁합 ×1.15 / 안 맞음 ×1.05 |
| 전열 계수 | 0.6–1.3. 탱커·브루저 수준과 탱템·브루저템 장착에 따라 정해진다 |
| 시너지 계수 | 덱 핵심 기물 종류를 보드에 갖춘 비율에 따라 최대 +30% |
| 승리 확률 | P(내 승) = P_me^k / (P_me^k + P_opp^k), k = 3 |

### 순위 보상 (랭커식 비대칭)

중간 보상은 없다. 게임 종료 시 순위에 따라 보상을 받고, 에이전트가 탈락하면 에피소드가 끝난다.

| 순위 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 랭커식 (기본) | +1.0 | +0.7 | +0.45 | +0.2 | −0.35 | −0.65 | −1.0 | −1.4 |
| 대칭 (비교용) | +1.0 | +0.71 | +0.43 | +0.14 | −0.14 | −0.43 | −0.71 | −1.0 |

랭커식 보상은 하위권 손실을 크게 잡는다. 평균을 뺀 `ranker_centered`도 대조군으로 둔다.

### 상대 봇과 로비

| 봇 | 주력 라인 | 운영 특징 |
|---|---|---|
| `reroll` | 리롤 | 레벨 6–7에서 슬로우롤, 딜템 우선 |
| `fourcost` | 4코 | 레벨 8 이후 20까지 리롤, 이자 유지 |
| `highvalue` | 고밸류 | 최대 이자, 레벨 9 전에는 리롤하지 않음 |
| `fasthv` | 고밸류(빠른 템포) | 1차 파일럿 정책의 행동 통계를 옮긴 메타 반영 봇 |
| `random` | 없음 | 유효 행동 중 무작위 |
| `adaptive_rv2` | 매 결정 다시 고름 | 기준선 전용. 리롤 도우미 보유 → 리롤, 그 외 4코. 캐리는 재료 차 ≥ 2면 많은 쪽, 아니면 덜 붐비는 쪽 |
| `adaptive` | 매 결정 다시 고름 | 기준선 전용. 위 규칙 + 리롤 뭉치 → 리롤, 이자 확장·큰 그림 → 고밸류 |

- **기본 로비 (`default`)**: `reroll` 2, `fourcost` 2, `highvalue` 1, `fasthv` 2.
- **랜덤 로비 (`random`)**: 7자리를 라인 봇 4종에서 균등하게 뽑고, 50% 확률로 1자리를 `random`으로 바꾼다. 판마다 봇 파워에 로그정규 노이즈(σ = 0.1)를 준다.

## 3. 설치

```sh
uv sync
```

- uv가 없으면 `pip install uv`(또는 공식 설치 스크립트)로 설치한다.
- Python 3.13을 사용한다(`.python-version`). uv가 관리한다.
- PyTorch는 CUDA 12.8 빌드(`cu128` 인덱스, `pyproject.toml`)로 설치된다.
- GPU 확인:

```sh
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

개발 환경(RTX 4060 8GB)에서는 `True NVIDIA GeForce RTX 4060`이 출력된다. `False`이면 학습과 평가는 CPU로 돈다(평가 스크립트는 `--device cpu`로 강제할 수 있다).

## 4. 테스트

```sh
uv run pytest -q                       # 기본: 환경 v1
TFTRL_ENV_VERSION=2 uv run pytest -q   # 환경 v2 (PowerShell: $env:TFTRL_ENV_VERSION='2'; uv run pytest -q)
TFTRL_ENV_VERSION=3 uv run pytest -q   # 환경 v2.1 = v2 + PvE 연패 모드 금지
```

2026-12-09 확인: 세 모드 모두 `230 passed`(약 60초). 버전에 의존하는 테스트는 픽스처(`tests/conftest.py`)로 버전을 고정하므로 어느 모드에서도 돈다. `tests/test_env_v2.py::test_v1_mode_reproduces_v1_commit`은 v1 모드가 v2 이전 커밋과 같은 판을 내는지(고정 시드 골든 값) 확인한다.

## 5. 사용법

### 5.1 밸런스 검증

```sh
uv run python scripts/balance_check.py --games <N> --seed <S> --win-k <K> --workers <W> --out <경로> [--set NAME=VALUE]
```

봇 평균 등수, 라운드별 레벨 곡선, 파워비별 승률, k 민감도를 측정한다. 2000판 실행은 병렬 16 프로세스에서 약 50초가 걸렸다(`results/balance_report.md`). 환경 처리량은 다음으로 잰다.

```sh
uv run python scripts/benchmark_env.py --n-envs <N> [<N> ...] --seconds <초> --out <경로>
```

### 5.2 학습

```sh
uv run python scripts/train.py --algo {dqn,ppo,ppo_mf} --seed <S> --reward {ranker,ranker_centered,symmetric} --lobby {default,random} --total-steps <N> --n-envs <N> --out runs/<name>
```

예시 (2차 파일럿 설정, 무거운 명령):

```sh
uv run python scripts/train.py --algo ppo --total-steps 3000000 --n-envs 8 --seed 0 --reward ranker --out runs/pilot2_ppo
```

`--algo ppo_mf`는 행동 출력 분리 PPO(확장 B1)다. 공유 트렁크는 PPO와 같고 정책 출력만 phase별 독립 헤드(라운드 결정은 레벨업·리롤·라인·연패 4개)로 나눈다. 헤드별 엔트로피는 `train_log.csv`의 `ent_*` 열에 남는다. 평가·리플레이 로더는 체크포인트의 `"algo": "ppo_mf"` 키로 알아서 인식한다.

주요 옵션: `--lr`, `--ent-coef`(PPO·PPO-MF), `--eps-decay-frac`·`--train-every`(DQN), `--win-k`, `--eval-games`, `--device`. 결과는 `runs/<name>/`에 `config.json`, `train_log.csv`, `eval_curve.csv`, `checkpoints/step_<n>.pt`, `model.pt`로 저장된다.

### 5.3 평가

```sh
uv run python scripts/evaluate.py --policy <runs/<name>/model.pt | bot:reroll | bot:fourcost | bot:highvalue | bot:fasthv | bot:random> --lobby {default,fasthv,fourcost,highvalue,random,reroll} --games <N> --seed <S> --out results/eval/<tag>.csv
```

예시 (5판, 임시 경로에 저장해 동작을 확인):

```sh
uv run python scripts/evaluate.py --policy bot:reroll --games 5 --out <임시경로>.csv
```

결과 한 줄: `bot:reroll on default: 5 games, mean placement 6.600, top4 0.000, win 0.000, bot2 0.400`. 판별 CSV(`<tag>.csv`)와 결정 로그(`<tag>_decisions.csv`) 두 파일이 만들어진다. 1000판 평가는 `--seed 12345 --games 1000`을 쓴다(본 실험과 같은 판 집합).

### 5.4 실험 일괄 실행

`scripts/run_experiments.ps1`은 학습 큐와 평가 큐를 실행한다. 그룹은 `main`, `reward`, `lobby-gen`, `hp-min`, `hp-extra`, `ppo-mf`(확장 B1), `bots`다. 쉼표로 여러 그룹을 한 큐로 묶을 수 있고, `-Parallel`(기본 4)로 동시 실행 수를 정한다.

```powershell
# 학습: 그룹을 하나의 큐로, 최대 4개 동시
powershell -File scripts/run_experiments.ps1 -Group main,reward,lobby-gen,hp-min,hp-extra -Parallel 4
# 평가: 그룹의 모든 run을 기본 로비 1000판 (main·lobby-gen은 로비 변형 4종 추가)
powershell -File scripts/run_experiments.ps1 -Group main -Mode eval
# 봇 기준선 5종 평가
powershell -File scripts/run_experiments.ps1 -Group bots -Mode eval
```

- 학습 출력: `runs/<group>_<algo>_s<seed>_<tag>/`, 평가 출력: `results/eval/<run>.csv`(기본 로비), `results/eval/<run>__<lobby>.csv`(로비 변형), `results/eval/bot_<name>.csv`(봇).
- 이미 `model.pt`나 평가 CSV가 있으면 건너뛴다(중단 후 재시작 안전). 실패한 작업은 1회 자동 재시도한다.
- 콘솔 로그는 `runs/exp_logs/`, 작업별 시각·종료 코드는 `runs/exp_logs/jobs.csv`에 남는다(둘 다 커밋하지 않는다).
- 본 실험 기록(41개 run, 평가 98개, 학습 약 6시간)은 `results/experiments.md`에 있다.

### 5.5 분석

분석은 두 단계다. 먼저 경합·증강 평가 기록을 만들고, 그다음 `analyze.py`가 그림·표·요약을 만든다.

```sh
# 1) 결정 시점 라인 경합 기록 (run마다, 봇마다). 기본 출력: results/eval/<run>__contention.csv
uv run python scripts/eval_contention.py --policy runs/<name>/model.pt
uv run python scripts/eval_contention.py --policy bot:fasthv
# 2) 제시된 증강과 고른 증강 기록. 기본 출력: results/eval/<run>__augments.csv
uv run python scripts/eval_augments.py --policy runs/<name>/model.pt
# 3) 그림(figures/*.png), 표(figures/tab_*.md), 요약(results/summary.md) 생성
uv run python scripts/analyze.py --runs runs --eval results/eval --out figures --summary results/summary.md
```

- `eval_*` 스크립트는 `evaluate.py`와 같은 판 집합(같은 seed·로비·판 수)을 다시 돌린다. 기록의 등수는 `evaluate.py` 결과와 같다.
- `analyze.py`는 `results/summary.md`의 `<!-- 수동 해석 시작 -->` ~ `<!-- 수동 해석 끝 -->` 블록을 보존한다. 자동 생성 수치 절만 새로 쓴다.
- 모든 수치는 평균 ± 95% 신뢰구간이다. run(시드)이 여럿인 조건은 시드별 값으로, 봇은 판 단위로 계산한다.
- 비교는 CI 겹침이 아니라 검정으로 한다. 정책 vs 봇은 같은 판 짝지은 차이(시드별 평균 → 시드 간 t), 두 학습 조건은 Welch t, 성능 비교 24개는 Holm 보정(`figures/tab_stat_tests.md`). p ≥ 0.05는 "검출되지 않음(검정력 제한)"으로 쓴다.
- `ppo-mf` 그룹은 메인 표·PPO 붕괴 표·`figures/tab_ppo_mf.md`에, 적응형 봇 2종(`results/eval/bot_adaptive*.csv`)은 메인 표·그림과 짝지은 비교 표에 들어간다. `--policy-games N`(기본 100)은 PPO 계열 확률적 정책 라인 엔트로피 표의 run당 판 수다(`runs/<run>/model.pt` 필요, 0이면 건너뜀).

### 5.6 개입 실험과 적응형 봇 기준선

```sh
uv run python scripts/intervene.py                   # results/intervention.md, figures/fig_intervention.png
uv run python scripts/intervene.py --rerun-adaptive  # 적응형 봇 1000판 평가 CSV를 다시 만든다
```

- 관측 개입: main DQN·PPO 10개 정책이 직접 둔 500판(`--states-games`)의 2단계 이후 라운드 결정 상태에서 관측의 한 칸(리롤 도우미, 재료 AD↔AP, 경합 ±2명, 대조로 목돈)만 바꾸고 같은 마스크로 정책 출력을 다시 계산한다. 환경 상태는 그대로인 관측 민감도 실험이다. 학습은 하지 않는다(`runs/main_*/model.pt` 필요).
- 적응형 봇: `adaptive_rv2`·`adaptive`를 기본 로비 0번 자리에서 1000판(seed 12345) 평가하고 main DQN과 같은 판끼리 비교한다. 이 봇은 경합 계산에 로비가 필요해 `evaluate.py --policy bot:adaptive`로는 돌지 않는다.

### 5.7 재현 순서

설치(`uv sync`) → 테스트(`uv run pytest -q`) → 밸런스 검증(`balance_check.py`) → 실험(`run_experiments.ps1`의 학습 → `-Mode eval`, 봇은 `-Group bots -Mode eval`) → 경합·증강 평가(`eval_contention.py`, `eval_augments.py`) → 개입 실험·적응형 봇(`intervene.py`) → 분석(`analyze.py`) → 보고서 생성(`scripts/make_report.py --v2-results results/v21/v1_vs_v21.md`, `report/report.pptx`). 환경 v2.1 재실험은 §7.6. 학습 결과 체크포인트는 `runs/`에 쓰이며 커밋하지 않는다. 학습된 모델은 Release에서 받을 수 있다(§8).

## 6. 리플레이 뷰어

한 판을 브라우저에서 자동 재생하는 뷰어다. 외부 라이브러리를 쓰지 않는 HTML과 바닐라 JS로 만든다.

### 기록

```sh
uv run python scripts/record_game.py --policy models/main_dqn_ranker_seed3.pt --seed 20008 --out viewer/replays/c_dqn_s3_reroll_helper.js --title "제목" --desc "설명"
uv run python scripts/record_game.py --policy bot:fasthv --seed 7 --out <임시경로>/bot.js --no-index
```

- 시드는 `evaluate.py`의 게임 시드와 같다. 같은 시드·정책이면 평가와 같은 판이 나온다.
- 기록할 때마다 `viewer/replays/index.js`(드롭다운 목록)가 자동으로 갱신된다. 갱신을 막으려면 `--no-index`를 붙인다.

### 열기

`viewer/index.html`을 브라우저로 연다(더블클릭, `file://`로 그대로 동작). 위쪽 드롭다운에서 샘플을 고르거나 "파일 열기"로 `.js`/`.json` 리플레이를 연다.

- 재생/일시정지 `Space`, 장면 이동 `←`/`→`, 라운드 이동 `Shift+←`/`Shift+→` 또는 ⏮/⏭·슬라이더, 속도 0.5–4×
- 관전 대상: 오른쪽 위 선택 상자 또는 왼쪽 순위표의 행을 클릭

### 샘플 4개 (본 실험 모델, 기본 로비)

| 파일 | 모델 | 시드 | 에이전트 순위 | 볼거리 |
|---|---|---|---|---|
| `a_dqn_top.js` | `main_dqn_ranker_seed1` | 20012 | 1위 | 2-1부터 4코-AP 고정, 3-2 롤다운 후 13연승, 4-5에 27회 리롤 |
| `b_dqn_loss_streak.js` | `main_dqn_ranker_seed1` | 20070 | 2위 | 6연승 중 3-6·3-7 연패 운영으로 연승을 끊고 84골드 모아 4-3 롤다운 |
| `c_dqn_s3_reroll_helper.js` | `main_dqn_ranker_seed3` | 20008 | 1위 | 2-1 리롤 도우미 선택 직후 고밸류 → 리롤-AP 전환, 3-7 첫 3성, 4-1 19회 리롤, 8연승 |
| `d_ppo_contrast.js` | `main_ppo_ranker_seed1` | 20021 | 1위 | 비교용 PPO: 4코-AP 9연승 |

(a)(b)의 seed1 DQN은 리롤 도우미를 고르지 않으므로, 리롤 도우미 전환을 보여 주는 (c)는 seed3 모델로 기록했다.

![리플레이 뷰어: 리롤 도우미 선택 후 3성 완성](viewer/screenshots/3_dqn_s3_reroll_helper_3star.png)

## 7. 결과 요약

- 학습: DQN 5시드, PPO 5시드(ranker 기본 설정)와 설정 변형(보상, 로비, 하이퍼파라미터)으로 41개 run. 외부 검토 뒤 행동 출력 분리 PPO 5개 run을 더했다.
- 평가: 각 run을 기본 로비 1000판(seed 12345–13344, greedy)으로 평가한다. 평균 등수는 낮을수록 좋다(1 = 1등).
- 전체 수치와 해석: [`results/summary.md`](results/summary.md)
- 개입 실험과 적응형 봇: [`results/intervention.md`](results/intervention.md)
- 확장 B1: [`results/b1_ppo_mf.md`](results/b1_ppo_mf.md)
- 실행 기록: [`results/experiments.md`](results/experiments.md)

**통계 표현.** 에이전트는 시드 단위 95% CI, 봇은 판 단위 CI다. 비교는 검정으로 한다(정책 vs 봇: 같은 판 짝지은 비교, 두 학습 조건: Welch t, 성능 비교 24개: Holm 보정). p ≥ 0.05는 "효과 없음"이 아니라 "이 시드 수로는 검출되지 않음"이다.

### 7.1 연구 질문 판정

- **DQN: 부분적으로 그렇다.**
  - 아이템과 경합에 맞춘 캐리 유형 선택은 5개 시드 모두에서 보인다(경합은 상관 수준의 근거).
  - 증강에 맞춘 라인 전환은 리롤 도우미 하나에서만, 그 증강을 고르는 4개 시드에서 보인다.
- **PPO: 아니다(greedy 평가 기준).** 모든 run이 한 라인에 고정됐다. 확률적 정책도 라인 엔트로피 0.44 ± 0.27 nats(최대 1.79)로 한 라인에 몰려 있다.

| 근거 | DQN (시드 5) | PPO (시드 5, greedy) |
|---|---|---|
| 증강 → 라인 (리롤 도우미 획득 전후 이중차분) | **+9.7 ± 6.1%p** (시드 4개 모두 양수). 획득 전 초과분 +3.5 ± 3.8%p도 4/4 시드 양수 → 주로 증강 → 라인이지만 선택 편향이 일부 섞임 | +4.3 ± 9.7%p, 검출되지 않음 |
| 증강 → 라인 (관측 개입: 리롤 도우미 칸 켜기) | **+8.6 ± 5.9%p** (5/5 시드). 형식이 같은 대조 칸(목돈)은 반대 방향 −4.5%p | +3.1 ± 10.1%p, 검출되지 않음 |
| 아이템 → 캐리 유형 (첫 회전초밥 전 2-1~2-3, 무작위 재료) | AP 재료 ≥ 2×AD일 때 AP 캐리 비율이 **+28.2 ± 8.2%p** 높음(5/5). 관측 개입(재료 교환)의 직접 효과는 +7.2 ± 3.6%p로 훨씬 작다 | 시드마다 한쪽에 고정(차이 0%p) |
| 경합 → 캐리 유형 (5-1, 재료 부호로 층화) | P(AP \| AD 쪽 붐빔) − P(AP \| AP 쪽 붐빔) = 층화 전 +41.4 → **층화 후 +29.1 ± 10.6%p** (5/5, 모든 층 양수). 관측 개입으로는 경합 칸 효과가 무관한 입력과 구별되지 않음 | 시드마다 한쪽 고정 |
| 경합 → 라인 종류 (랜덤 로비 평가) | 검출되지 않음 (랜덤 로비 학습 DQN 3개 중 2개 시드에서만 약한 반응) | 검출되지 않음 |

- 2-1 이후 전체 재료 → 캐리(+55.0 ± 12.0%p)는 근거로 쓰지 않는다. 회전초밥에서 고른 재료가 섞여 역인과(캐리 → 재료)가 포함된 값이다.
- 증강 판정은 시드별로 읽는다.
  - DQN s1은 리롤 도우미를 600번 제시받아 **2번(0.3%)** 골랐다(획득 2판). 그 시드는 CI에서 뺐다(획득 20판 미만 제외 규칙은 결과를 본 뒤 정했다).
  - 저장한 "최고 DQN"(`main_dqn_ranker_seed1`, 3.289등)이 이 시드다. 증강 행동 리플레이는 seed3 모델로 기록했다.
- 리롤 뭉치에 따른 라인 전환은 검출되지 않았다(+0.9 ± 4.2%p). 이 환경에서는 4코 라인이 최적(강제 평가 4코봇 4.05 vs 리롤봇 4.65)이고 무료 리롤이 한 라운드에 다 쓰인다. 실패가 아니라 최적 행동과 맞다.
- **연패 운영은 PvP 라운드 기준으로 센다.** PvE 라운드의 연패 선택은 효과가 없어 뺐다.
  - DQN이 PvP 연패 운영을 쓴 판: **29.6 ± 7.9%**(판당 0.41라운드)
  - 이전에 쓴 "73%"는 PvE 선택까지 센 값이다.
- 위험 관리는 약한 신호만 있다.
  - 초반 파워가 약한 판에서 PvP 연패를 조금 더 쓴다(+0.044 ± 0.023라운드, 5/5 시드).
  - 증강 등급 합(≥3 vs ≤1)에 따른 1등 비율(12.0% vs 13.4%, p = 0.32)은 검출되지 않았다.

### 7.2 DQN vs PPO, 봇 대비 위치 (기본 로비, 1000판)

| 정책 | 평균 등수 | 4등 이내 | 1등 | 7·8등 |
|---|---|---|---|---|
| DQN (ranker, 시드 5) | **3.551 ± 0.240** | 71.5 ± 6.1% | 12.2 ± 2.6% | 8.9 ± 3.7% |
| PPO (ranker, 시드 5) | 3.962 ± 0.631 | 61.1 ± 13.8% | 11.0 ± 3.0% | 12.6 ± 7.7% |
| PPO-MF (행동 출력 분리, 시드 5) | 4.104 ± 0.571 | 56.9 ± 11.6% | 11.9 ± 6.4% | 13.8 ± 4.3% |
| 빠른고밸류봇 (최강 봇) | 4.027 ± 0.155 | 57.2 ± 3.1% | **23.5 ± 2.6%** | 24.1 ± 2.7% |
| 4코봇 | 4.182 ± 0.123 | 55.4 ± 3.1% | 8.6 ± 1.7% | 15.0 ± 2.2% |
| 적응형 봇 (rv2 규칙, 주 기준선) | 4.198 ± 0.127 | 55.6 ± 3.1% | 9.2 ± 1.8% | 16.4 ± 2.3% |
| 적응형 봇 (과제 규칙) | 4.516 ± 0.135 | 49.2 ± 3.1% | 8.7 ± 1.7% | 22.5 ± 2.6% |
| 리롤봇 | 4.669 ± 0.128 | 46.2 ± 3.1% | 7.7 ± 1.7% | 23.3 ± 2.6% |
| 고밸류봇 | 5.962 ± 0.133 | 23.3 ± 2.6% | 6.0 ± 1.5% | 52.7 ± 3.1% |
| 랜덤봇 | 7.707 ± 0.036 | 0.1% | 0.0% | 96.0% |

- **DQN은 가장 강한 봇보다 평균 등수가 좋다(v1 환경; v2.1에서도 최강 봇 대비 5/5 시드로 좋지만 v2 재학습에서는 검출되지 않아 경계, §7.6).**
  - 같은 판 짝지은 비교: DQN − 빠른고밸류봇 = −0.48 ± 0.24등(p = 0.005), 5/5 시드가 판 단위로 0 미만이다.
  - 24개 비교에 Holm 보정을 하면 p = 0.11이다(4코봇·리롤봇·고밸류봇과의 차이는 보정 후에도 유의).
  - DQN은 "꾸준한 순방형"(4등 이내 71.5%), 빠른고밸류봇은 "고점·저점형"(1등 23.5%, 7·8등 24.1%)이다. "봇보다 낫다"는 평균 등수·4등 이내·7·8등 기준으로만 쓴다.
- DQN과 PPO의 평균 등수 차이(−0.41 ± 0.62등, Welch p = 0.15)는 이 시드 수로 검출되지 않는다. PPO는 시드 간 편차가 크고(3.28–4.67), 성적은 고정된 라인으로 거의 정해진다.
- 학습 곡선(`figures/fig_learning_curves.png`): DQN은 4M 스텝에서도 좋아지는 중이다(체크포인트 앞 200판 기준 3.46, 본 평가 1000판은 3.551 — 같은 모델의 다른 판 표본). PPO는 2M 이후 거의 평탄하다.

### 7.3 설정 비교 (기본 로비, 시드 평균 ± 95% CI)

| 그룹 | 설정 | 시드 수 | 평균 등수 | 기본값 대비 (Welch) |
|---|---|---:|---|---|
| main | DQN, ranker | 5 | 3.551 ± 0.240 | — |
| main | PPO, ranker | 5 | 3.962 ± 0.631 | — |
| reward | DQN, symmetric | 5 | 3.416 ± 0.192 | −0.13 ± 0.26, p = 0.26 |
| hp-extra | DQN, ranker_centered | 5 | 3.516 ± 0.355 | −0.04 ± 0.37, p = 0.83 |
| lobby-gen | DQN, 랜덤 로비 학습 | 3 | 3.895 ± 0.312 | +0.34 ± 0.28, p = 0.023 (Holm 후 유의하지 않음) |
| hp-min | DQN, eps_decay_frac 0.1 | 3 | 3.484 ± 0.473 | −0.07 ± 0.37, p = 0.66 |
| hp-extra | DQN, lr 3e-4 | 3 | 4.027 ± 0.301 | **+0.48 ± 0.27, p = 0.005** (1등 비율 −6.8%p, Holm 후에도 p = 0.028) |
| hp-min | PPO, ent_coef 0.03 | 3 | 4.180 ± 1.906 | p = 0.69 |
| hp-min | PPO, ent_coef 0.05 | 3 | 3.941 ± 0.545 | p = 0.94 |
| hp-extra | PPO, lr 1e-3 | 3 | 3.851 ± 1.085 | p = 0.76 |
| hp-extra | PPO, lr 1e-4 | 3 | 4.561 ± 1.795 | p = 0.29 |
| ppo-mf | PPO-MF (행동 출력 분리) | 5 | 4.104 ± 0.571 | PPO 대비 +0.14 ± 0.38, p = 0.66 |

- 보상 방식(랭커식 vs 대칭 vs ranker_centered)의 차이는 이 시드 수로 검출되지 않는다. 비대칭 보상이 7·8등을 줄이고 연패를 늘린다는 예상은 지지되지 않았다.
- 시험한 하이퍼파라미터 중 DQN 학습률만 성능을 바꿨다(lr 3e-4가 나쁨). 3시드 설정은 CI가 넓다(t(df=2) = 4.303).
- 랜덤 로비로 학습한 DQN은 랜덤 로비 평가에서도 기본 로비 학습 DQN보다 좋지 않다(3.63 vs 3.46, 보정 후 검출되지 않음).

### 7.4 추가 분석 (외부 검토 반영)

- **관측 개입 실험**: 관측 한 칸만 바꾸면 DQN은 리롤 도우미(+8.6%p)·재료(+7.2%p) 칸에 기대 방향으로 반응하고(5/5 시드), 경합 칸 반응은 무관한 대조 칸과 구별되지 않는다. PPO의 greedy 선택은 거의 바뀌지 않는다(환경 수준 반사실이 아닌 관측 민감도 실험).
- **적응형 봇 기준선**: 매 결정 라인을 다시 고르는 손으로 짠 규칙 봇(4.198등)도 DQN에 같은 판 5/5 시드로 진다(+0.647 ± 0.240등, v1 환경; v2.1에서도 5/5 시드, v2 재학습에서는 검출되지 않음, §7.6). 고정 라인 봇만 이겨서 생기는 순환성 우려를 줄인다.
- **확장 B1, 행동 출력 분리 PPO**: 96개 조합을 하나의 softmax로 뽑지 않고 헤드로 나눠도 5개 시드 모두 한 라인(모두 리롤)에 붕괴했다(확률적 라인 엔트로피 0.11 ± 0.07 nats). "단일 softmax 구조"는 붕괴의 주원인이 아니다.

### 7.5 한계와 환경 감사

결과를 낸 뒤 v1 환경을 TFT 숙련자 관점에서 감사했다(봇 시뮬레이션, 결정 로그 집계, 반사실 실험; 학습 없음). 아래는 모두 **v1 규칙의 성질이고 모든 run과 봇에 똑같이 적용됐다.** 같은 v1 게임 안의 순위 비교는 공정하지만, 순위 차이가 실제 TFT 운영 실력 차이를 뜻하지는 않는다. 전열 계수도 중반 이후 포화되어 아이템 결론은 AD/AP 축으로만 읽는다. 자세한 수치는 [`results/summary.md`](results/summary.md) §13, 보고서 슬라이드 29–30에 있다. 이 결함을 고친 v2.1 재실험은 §7.6이다.

| 문제 | 크기 | 영향 |
|---|---|---|
| PvE 몬스터 과강 | 스테이지 1 PvE 승률 16–28%, 4-7까지 재료 7.4개(의도의 약 70%) | 아이템 압력이 약하다. 아이템 경제는 일반화하지 않는다 |
| 패배의 미학 = 지배 증강 | 피해 ×0.8이 연패와 무관하게 모든 패배에 적용, 선택률 90–96% | 증강 선택 결과의 상당 부분이 이 증강 하나. 빠른고밸류봇이 피하면 +0.73등. 1순위로 고르는 봇은 빠른고밸류봇뿐이라 라인 봇 대비 우위의 일부(약 0.2등)는 이 증강 활용 |
| 패배 피해 약 70% | 종료 중앙값 7-1(실제 6-5) | 연패·위험 관리의 체력 비용이 실제보다 작다(RQ3) |
| 초반 2성 부재 · 아이템 기여 0 | 4코·고밸류 라인은 4-1에도 2성 0–3%, 스테이지 2 아이템 보유자의 78%는 아이템 기여 0 | 초반 결정의 결론은 일반화하지 않는다 |
| 덱 전환 시 보드 붕괴 | 스테이지 4 이후 DQN이 라벨을 바꿔 파워가 절반 미만이 되는 일이 판당 0.37회, 그중 71%는 바로 되돌림 | 손해는 거의 DQN만 보지만 금지해도 등수가 좋아지지 않았다. 피벗 통계는 과대해석 주의 |
| 고밸류봇 강제 연패 | 제거하면 −0.72등 | 로비의 고정 약한 자리. 고밸류봇 대비 우위는 과장 |

**이상해 보이는 행동 대부분은 이 환경에서 합리적이다(시험한 숙련자식 대안 대부분이 더 나빴다).** 표준 레벨 곡선을 강제하면 DQN·PPO·PPO-MF가 0.51–0.84등 나빠진다(각 5/5 시드). 재료 즉시 조합을 강제하면 0.14–0.19등, 4코봇이 이자 확장을 항상 고르면 0.28등 나빠진다. 봇이 골드를 쓰게 하면 오히려 약해진다(4코봇 4.19 → 4.57등, 원인은 레벨이 보드 파워에 없는 설계로 추정). 단 4코 라인은 L8이 중요하다.

그 밖의 한계(시드 수와 검정력, 봇 기준 튜닝의 순환성, 관측 부족, 관찰 연구의 인과 범위, PPO 붕괴)는 `results/summary.md` §7에 있다.

### 7.6 v2.1 환경: 감사 결함을 고치고 PvE 연패를 막아 다시 학습

- 환경 v2: 감사 결과로 정한 수정 F1–F6(`docs/superpowers/specs/2026-12-09-env-v2-design.md`)을 적용했다.
- **v2.1 = v2 + PvE 연패 모드 금지.** v2 검증에서 DQN이 몬스터(PvE) 라운드에서도 연패 모드(보드 ×0.5)를 고르는 것을 발견했다(연패 선택의 63–83%). 이득은 없었지만(막아도 −0.003 ± 0.041등) 실제 게임에서는 말이 안 되는 선택이라 행동 마스크로 없앴다.
- 마스크는 PvE 라운드(1-2~1-4, x-7)에서 연패 모드 행동만 막는다. 레벨업·리롤·라인 선택은 그대로 두고, 봇도 같은 마스크를 따른다.
- 재학습: 본 실험(DQN·PPO 각 시드 0–4, 4M 스텝, n_envs 8, 랭커식 보상, 기본 로비 학습)을 처음부터 다시 돌리고 기본 로비 1000판(seed 12345–13344, greedy)으로 평가했다. 봇 기준선도 v2.1에서 다시 평가했다.

관련 파일:

- 전체 판정: [`results/v21/v1_vs_v21.md`](results/v21/v1_vs_v21.md)
- 밸런스: [`results/v21/balance_v21.md`](results/v21/balance_v21.md)(v1 → v2 비교는 [`results/v2/balance_v2.md`](results/v2/balance_v2.md))
- 수치표: [`results/v21/v1_vs_v21_tables.md`](results/v21/v1_vs_v21_tables.md)
- 분석 출력: [`results/v21/summary_v21.md`](results/v21/summary_v21.md)·`figures/v21/`
- 보고서 슬라이드 31–32(학습 정책끼리 대결은 33)

이전 v2 학습 결과는 `results/v2/`·`figures/v2/`에 그대로 보존했다.

**무엇을 고쳤나** (봇만 있는 로비 2000판, seed 0, v1 → v2. v2.1의 봇 대전은 v2와 같다.)

| 수정 | 내용 | v1 → v2 / v2.1 |
|---|---|---|
| F1 PvE 몬스터 약화 | 스테이지 1·x-7 몬스터 파워 재조정 | PvE 승률 1-2·1-3·1-4 17·29·21% → 93·94·94%, x-7 16–68% → 80–82%. 4-7까지 재료 7.47 → 10.12개 |
| F2 패배의 미학 | 피해 감소를 연패 중(streak ≤ −2)에만 | 2-1 강제 시 3.57등(15종 중 1위) → 4.24등(6위) |
| F3 패배 피해 확대 | 가산항 = 승자 레벨 × (0.3 + 0.7·r^0.5) | 탈락 중앙값 8등 5-2 → 5-1, 우승 확정 7-1 → 6-5(실제 TFT 5-1 / 6-5) |
| F4 보유 기물 기준 파워 | 6개 라인 중 보유 기물로 가장 강한 라인으로 계산, 라벨은 구매·리롤 목표만 | 라벨을 한 라운드 바꿔도 보드가 무너지지 않는다 |
| F5 초반 2성·아이템 | 스테이지 ≤ 3에서 보유 기물 사본 구매, 덱 캐리가 없으면 가장 강한 기물에 아이템 | 2-1 보드에 2성이 있는 비율 0 → 29% |
| F6 고밸류봇 | 스테이지 2 강제 연패 제거 | 6.08 → 5.61등 |
| v2.1 PvE 연패 금지 | PvE 라운드에서 연패 모드 행동 마스크 | 에이전트의 PvE 연패 선택 DQN 13.9%(v2) → **0%**(5시드 4,646회 → 0회). 봇 대전(500판 확인)과 봇 기준선 등수는 v2와 판별로 같다 |

G1 밸런스 기준은 고밸류봇(5.61 ± 0.09, 기준 [4.0, 5.0])만 미달이다. 원인은 봇 규칙(5-2 L9 전에는 리롤 안 함)으로 보이고, F1–F6 밖이라 면제하고 진행했다. 경제 증강 사이 강제 등수 차는 0.88 → 1.21로 커졌고, 목돈(강제 3.72등)이 새 강자 후보다.

**실행 방법.** 환경 버전은 `config.ENV_VERSION`이고 환경 변수 `TFTRL_ENV_VERSION`으로 정한다. 기본값은 **1**(보고서 본문 v1 결과 재현)이다. v2는 2, v2.1은 **3**이다. 하위 프로세스 벡터 환경에도 전달된다.

```sh
# bash
TFTRL_ENV_VERSION=3 uv run python scripts/train.py --algo dqn --seed 0 --reward ranker --total-steps 4000000 --n-envs 8 --out runs/v21_main_dqn_s0_ranker
TFTRL_ENV_VERSION=3 uv run python scripts/evaluate.py --policy models/v21_main_dqn_seed2.pt --games 1000 --seed 12345 --out <임시경로>/v21_dqn.csv
TFTRL_ENV_VERSION=3 uv run python scripts/balance_check.py --games 500 --seed 0 --out <임시경로>/balance_v21.md
# PowerShell: $env:TFTRL_ENV_VERSION='3' 를 먼저 실행
# 일괄 실행(v21 작업에는 TFTRL_ENV_VERSION=3이 자동 설정됨; v2 작업은 2)
powershell -File scripts/run_experiments.ps1 -Group v21-main -TotalSteps 4000000 -Parallel 5
powershell -File scripts/run_experiments.ps1 -Group v21-main,v21-bots -Mode eval
# 적응형 봇 기준선은 intervene.run_adaptive('adaptive_rv2', 1000, 12345, Path('results/v21/eval'))를 TFTRL_ENV_VERSION=3으로 실행
# v1 대 v2.1 비교표 (v2는 인자 없이)
uv run python scripts/compare_v1_v2.py --v2 results/v21/eval --v2-prefix v21_main --v2-name v2.1 --out results/v21/v1_vs_v21_tables.md
```

**결과 요약** (시드 5, 각 환경의 기본 로비 안. "짝지은" = 같은 판 에이전트 − 봇 등수, 시드 단위 t, 음수 = 에이전트가 좋음; p는 다중 비교 보정 전)

| 지표 | v1 | v2.1 |
|---|---|---|
| 평균 등수 DQN / PPO | 3.55 ± 0.24 / 3.96 ± 0.63 | 3.91 ± 0.19 / 4.10 ± 0.30 |
| DQN − 빠른고밸류봇 | −0.48 ± 0.24, p = 0.005 (5/5) | −0.45 ± 0.19, p = 0.003 (5/5) |
| DQN − 적응형 봇 rv2 (v2.1 최강 봇, 4.31) | −0.65 ± 0.24, p = 0.002 (5/5) | −0.40 ± 0.19, p = 0.004 (5/5) |
| PPO − 빠른고밸류봇 / 적응형 봇 rv2 | −0.07 / −0.24, 검출되지 않음 | −0.26 / −0.21, 검출되지 않음 |
| 패배의 미학 선택률 DQN / PPO | 95.8 / 93.9% | 34.3 / 21.5% (p < 0.001) |
| 재료 → 캐리 (DQN, 2-1~2-3) | +28.2 ± 8.2%p (5/5) | +38.6 ± 27.7%p (5/5) |
| 리롤 도우미 이중차분 (DQN) | +9.7 ± 6.1%p (시드 4개) | +18.9 ± 27.1%p (시드 4개, p = 0.11, 검출되지 않음) |
| PvE 라운드 연패 선택 (DQN) | 13.0% | 0% |

- **유지되는 결론**:
  - DQN은 가장 강한 봇들(빠른고밸류봇, 적응형 봇 rv2)보다 평균 등수가 좋다(둘 다 5/5 시드).
  - DQN은 무작위 재료에 맞춰 캐리 유형을 고른다(5/5 시드).
  - PPO는 상위 봇과 구별되지 않는다.
  - 낮은 레벨 곡선은 레벨이 파워에 없는 설계의 결과다.
- **바뀌거나 약해진 결론**:
  - v1의 패배의 미학 90% 이상 선택은 피해 감소가 모든 패배에 적용되던 결함과 일치한다(v2.1 22–34%). F1–F6을 함께 바꿨으므로 원인을 F2 하나로 분리하지는 않았다.
  - DQN의 리롤 도우미 → 리롤 라인 반응은 시드 2/4에서만 뚜렷하다. 시드 평균으로는 검출되지 않는다.
  - 초반 재료가 약 1.8배가 되고 게임이 약 3라운드 짧아져, PvE·재료·게임 길이 한계는 완화됐다.
- **라벨 변경은 허점이 아니다**: F4 이후 라인 라벨은 구매·리롤 목표만 정한다. 그래서 바꾸는 비용이 거의 없고, DQN은 연속 결정의 58.9%에서 라벨을 바꾼다(v1 26.0%). v2 정책 감사에서 라벨을 고정하면 DQN +1.0등·PPO +1.2등 나빠졌고, 매 라운드 무작위로 바꾸면 DQN +1.35등 나빠졌다. 그래서 라벨 변경은 공짜 이득이 아니다.
- **v2 대비**: 같은 설정의 v2 재학습에서는 DQN − 적응형 봇 rv2가 −0.27(p = 0.071, 3/5)이라 검출되지 않았다. v2.1과 v2의 평균 등수 차이(DQN −0.13 ± 0.31, p = 0.36)도 검출되지 않는다. 마스크 효과로 볼 근거는 없다. "DQN이 가장 강한 봇보다 낫다"는 재학습마다 유의성이 바뀌는 경계에 있는 결론이다.
- **주의**:
  - 환경 사이 평균 등수 차(DQN +0.36, p = 0.013)는 실력 차가 아니라 로비 안 위치 차다.
  - 리롤 도우미 이중차분은 사후 규칙(획득 판 ≥ 20)으로 시드를 거른 값이다.
  - PPO 라인 쏠림 지표(최다 라인 v1 100% → v2.1 60.2%)는 F4 때문에 v1과 직접 비교할 수 없다.
  - v2.1은 기본 로비만 평가했다.

**모델.**
- `models/v21_main_dqn_seed2.pt`(v2.1 기본 로비 3.682등)
- `models/v21_main_ppo_seed2.pt`(3.681등)

각각 v2.1 시드 중 기본 로비 평균 등수가 가장 좋은 시드다. v2.1 환경(`TFTRL_ENV_VERSION=3`)으로 평가해야 한다. 이전 v2 모델 `v2_main_*`도 그대로 둔다(`TFTRL_ENV_VERSION=2`). 모델 표는 §8에 있다.

**학습된 에이전트끼리 대결 (v2.1, 재학습 없음).** 봇 대신 학습 정책끼리 8인 로비를 채워 구성마다 500판을 돌렸다(판마다 좌석 무작위, greedy, 시드 777000). 자세한 표와 한계: [`results/v21/agent_vs_agent.md`](results/v21/agent_vs_agent.md), 보고서 슬라이드 33.

```bash
TFTRL_ENV_VERSION=3 uv run python scripts/agent_league_eval.py --config A --games 500 --seed 777000 --out results/v21/agent_vs_agent_A.csv   # B, C도 같은 방식
```

- **A (DQN s0–4 + PPO s0–2)**: DQN 5석 4.40 vs PPO 3석 4.66, 판별 짝지은 차이 −0.26 ± 0.15등. 단 가장 강한 정책은 ppo_s2(3.70)이고 순위는 봇 로비 순위와 거의 같다(ρ = 0.97).
- **B (DQN s2 × 8, 미러)**: 라인 분포는 봇 로비와 비슷하게(라인별 −5.3 ~ +4.3%p) 퍼지고, 같은 라인 경쟁자 1명당 +0.09등(95% CI 0.03–0.15)의 작은 손해가 있다. 정책은 경합을 피하지 않는다.
- **C (DQN 2 + PPO 2 + 봇 4)**: DQN 2석 3.94는 모든 봇보다 앞서고(적응형 rv2 대비 −0.68 ± 0.26), PPO s0·s1(5.04)은 모든 봇보다 뒤진다. 학습 4석 합계는 봇과 같다(−0.02 ± 0.15). 모든 모델이 고정 봇 상대로만 학습해 학습 정책은 분포 밖 상대다 → 셀프 플레이 학습은 향후 과제.

### 7.7 그림

![주요 결과: 기본 로비 평균 등수](figures/fig_main_bars.png)

![결정 시점 조건부 분석](figures/fig_decision_time_conditioning.png)

![관측 개입 실험](figures/fig_intervention.png)

![학습 곡선](figures/fig_learning_curves.png)

## 8. 학습된 모델

학습된 모델 17개는 [GitHub Release v1.0](https://github.com/thinkerdoun/tft-autobattler-rl/releases/tag/v1.0)에서 받는다. 저장소 `models/`에도 같은 파일이 있다.

- 각 파일은 그룹·설정별로 기본 로비 평균 등수가 가장 좋은 **단일 시드 최고값**이다(`main_dqn_ranker_seed3.pt`만 리플레이 샘플용으로 추가했다). 본문의 결과·통계 비교는 이 표의 단일 시드 값이 아니라 **시드 평균 ± 95% CI**를 기준으로 한다.
- `ppo-mf_ranker_seed4.pt`: 외부 검토 뒤 추가한 확장 B1(행동 출력 분리 PPO)의 최고 시드.
- `v21_main_*` 2개: 환경 v2.1 재실험(§7.6)의 최고 시드. `TFTRL_ENV_VERSION=3`으로 평가한다.
- `v2_main_*` 2개: 이전 v2 재실험의 최고 시드. `TFTRL_ENV_VERSION=2`로 평가한다.
- v2·v2.1 행의 평균 등수는 각 환경의 기본 로비 기준이라 다른 행과 직접 비교하지 않는다.

| 파일 | 그룹 · 알고리즘 · 설정 · 시드 | 기본 로비 평균 등수 |
|---|---|---:|
| `main_dqn_ranker_seed1.pt` | main · DQN · ranker · s1 | 3.289 |
| `main_dqn_ranker_seed3.pt` | main · DQN · ranker · s3 (리플레이 샘플용) | 3.711 |
| `main_ppo_ranker_seed1.pt` | main · PPO · ranker · s1 | 3.283 |
| `reward_dqn_symmetric_seed0.pt` | reward · DQN · symmetric · s0 | 3.243 |
| `lobby-gen_dqn_random_seed2.pt` | lobby-gen · DQN · 랜덤 로비 학습 · s2 | 3.755 |
| `hp-min_dqn_eps0.1_seed1.pt` | hp-min · DQN · eps_decay_frac 0.1 · s1 | 3.346 |
| `hp-min_ppo_ent0.03_seed2.pt` | hp-min · PPO · ent_coef 0.03 · s2 | 3.296 |
| `hp-min_ppo_ent0.05_seed1.pt` | hp-min · PPO · ent_coef 0.05 · s1 | 3.791 |
| `hp-extra_dqn_lr3e-4_seed1.pt` | hp-extra · DQN · lr 3e-4 · s1 | 3.896 |
| `hp-extra_dqn_ranker_centered_seed2.pt` | hp-extra · DQN · ranker_centered · s2 | 3.218 |
| `hp-extra_ppo_lr1e-3_seed2.pt` | hp-extra · PPO · lr 1e-3 · s2 | 3.445 |
| `hp-extra_ppo_lr1e-4_seed2.pt` | hp-extra · PPO · lr 1e-4 · s2 | 4.055 |
| `ppo-mf_ranker_seed4.pt` | ppo-mf · PPO-MF(행동 출력 분리) · ranker · s4 | 3.566 |
| `v2_main_dqn_seed2.pt` | v2-main · DQN · ranker · s2 (환경 v2) | 3.776 (v2) |
| `v2_main_ppo_seed1.pt` | v2-main · PPO · ranker · s1 (환경 v2) | 3.541 (v2) |
| `v21_main_dqn_seed2.pt` | v21-main · DQN · ranker · s2 (환경 v2.1) | 3.682 (v2.1) |
| `v21_main_ppo_seed2.pt` | v21-main · PPO · ranker · s2 (환경 v2.1) | 3.681 (v2.1) |

모델로 평가하고 리플레이를 기록하는 예:

```sh
uv run python scripts/evaluate.py --policy models/main_dqn_ranker_seed1.pt --lobby default --games 1000 --seed 12345 --out <임시경로>/my_run.csv
uv run python scripts/record_game.py --policy models/main_dqn_ranker_seed3.pt --seed 20008 --out <임시경로>/my_replay.js --no-index
TFTRL_ENV_VERSION=2 uv run python scripts/evaluate.py --policy models/v2_main_dqn_seed2.pt --lobby default --games 1000 --seed 12345 --out <임시경로>/my_v2_run.csv
TFTRL_ENV_VERSION=3 uv run python scripts/evaluate.py --policy models/v21_main_dqn_seed2.pt --lobby default --games 1000 --seed 12345 --out <임시경로>/my_v21_run.csv
```

2026-12-09 재현 확인: 기본(v1) 모드의 `main_dqn_ranker_seed1.pt` 20판과 v2 모드의 `v2_main_dqn_seed2.pt` 20판이 커밋된 `results/eval/main_dqn_s1_ranker.csv`, `results/v2/eval/v2_main_dqn_s2_ranker.csv`의 처음 20판과 등수가 모두 같다. v2.1 모드의 `v21_main_dqn_seed2.pt`·`v21_main_ppo_seed2.pt` 20판도 `results/v21/eval/v21_main_{dqn,ppo}_s2_ranker.csv`의 처음 20판과 같다.

## 9. 보고서

- [`report/report.pptx`](report/report.pptx): 발표·제출용 슬라이드(16:9, 본문 35장 + 부록 6장, 모두 41장). 슬라이드 29–30은 환경 감사, 31–32는 v2.1 환경 재실험(F1–F6과 PvE 연패 금지가 바꾼 것, v1 대 v2.1 판정), 33은 학습된 에이전트끼리 대결이다. `uv run python scripts/make_report.py --v2-results results/v21/v1_vs_v21.md`로 만든다(`--v2-results` 없이 만들면 슬라이드 31이 향후 과제 F1–F6인 33장 본문)
- [`report/report.pdf`](report/report.pdf): PDF 버전

## 10. 디렉터리 구조

```
pyproject.toml, uv.lock, .python-version
src/tftrl/
  config.py         # 모든 상수: 경제, 레벨표, 상점 확률, 풀 크기, 전투, 보상표, ENV_VERSION(기본 1, TFTRL_ENV_VERSION=2로 v2, 3으로 v2.1)
  units.py          # 기물 30종, 역할 6종
  items.py          # 재료 3종, 완성템 6종, 조합
  augments.py       # 증강 15종, 등급
  pool.py           # 공유 기물 풀, 상점 추첨, 재료 추첨
  player.py         # 플레이어 상태, 경제, 상점, 리롤
  board.py          # 보드 파워 v3, 전열·시너지 계수
  combat.py         # 승률, 패배 피해, 전투 해결
  actions.py        # 행동 96개 인코딩, phase 마스크
  lobby.py          # 8인 로비, 스케줄, 순위
  bots.py           # 봇 5종 + 적응형 봇 2종(기준선), 기본·랜덤 로비
  env.py            # TFTEnv (관측, 보상, 에피소드 로그)
  vec_env.py        # 벡터화 환경
  replay.py         # 리플레이 기록 (뷰어용 JSON·JS)
  logging_utils.py  # 학습·평가 CSV·JSON 기록
  stats.py          # 신뢰구간
  agents/           # networks.py (MLP, 마스크), dqn.py, ppo.py, ppo_mf.py (행동 출력 분리 PPO), common.py
scripts/
  train.py          # 학습 (DQN, PPO, PPO-MF)
  evaluate.py       # 평가 (모델 또는 봇)
  balance_check.py  # 밸런스 검증
  benchmark_env.py  # 환경 처리량 측정
  run_experiments.ps1  # 실험 일괄 실행 (학습·평가 큐)
  eval_contention.py   # 결정 시점 라인 경합 기록
  eval_augments.py     # 제시·선택 증강 기록
  intervene.py      # 관측 개입 실험 + 적응형 봇 기준선
  analyze.py        # 분석: 그림·표·results/summary.md
  record_game.py    # 리플레이 기록 (viewer/replays/*.js)
  make_report.py    # 보고서 pptx 생성
  compare_v1_v2.py  # 환경 v1 대 v2 / v2.1 비교표 (results/v2/v1_vs_v2_tables.md, results/v21/v1_vs_v21_tables.md)
tests/              # 모듈별 test_*.py, test_env_v2.py(v2 동작 + v1 골든 재현), conftest.py(버전 픽스처)
results/            # balance_report.md, benchmark.md, pilot*.md, summary.md, experiments.md, intervention.md, b1_ppo_mf.md, eval/, v2/(환경 v2: v1_vs_v2.md, balance_v2.md, summary_v2.md, eval/), v21/(환경 v2.1: v1_vs_v21.md, balance_v21.md, summary_v21.md, eval/)
figures/            # 그림 (fig_*.png), 표 (tab_*.md), v2/·v21/(환경 v2·v2.1 분석 출력)
models/             # 학습된 모델 17개 (Release v1.0과 같음, v2_main_* 2개는 환경 v2, v21_main_* 2개는 환경 v2.1)
report/             # report.pptx, report.pdf
viewer/             # index.html, app.js, style.css, replays/, screenshots/
docs/
  superpowers/specs/, superpowers/plans/
  research/         # 실제 TFT 조사 r1–r4
  related_work.md
runs/               # 학습 산출물 (.gitignore)
```

## 11. 참고 문서

- 설계 문서: `docs/superpowers/specs/2026-12-04-tft-autobattler-rl-design.md`
- 구현 계획: `docs/superpowers/plans/2026-12-04-tft-autobattler-rl.md`
- 리플레이 뷰어 설계: `docs/superpowers/specs/2026-12-05-replay-viewer-design.md`
- 환경 v2 설계: `docs/superpowers/specs/2026-12-09-env-v2-design.md`, 결과: `results/v2/v1_vs_v2.md`(v2), `results/v21/v1_vs_v21.md`(v2.1)
- 실제 TFT 조사: `docs/research/` (r1–r4)
- 결과 요약: `results/summary.md`, 개입 실험·적응형 봇: `results/intervention.md`, 확장 B1: `results/b1_ppo_mf.md`, 실행 기록: `results/experiments.md`
- 관련 연구, 수치 근거, 참고문헌: `docs/related_work.md`

