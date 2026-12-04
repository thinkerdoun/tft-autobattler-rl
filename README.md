# TFT식 8인 로비 오토배틀러 — DQN · PPO 강화학습 에이전트

강화학습개론 최종 프로젝트 (서강대, 1인). 저장소: https://github.com/thinkerdoun/tft-autobattler-rl

> **상태: 초안.** 본 실험이 진행 중이다. 결과, 학습된 모델, 보고서 항목은 "작성 예정"으로 표시되어 있다.

## 1. 프로젝트 소개

TFT식 오토배틀러에서 운영 의사결정만 추려 **8인 로비 시뮬레이터**를 직접 설계했다. 상점, 라운드 진행, 증강, 아이템, 보드 파워, 전투 승률, 연패, 순위 보상을 숫자 모델로 구현했다. 한 판은 라운드마다 한 번의 복합 결정(행동 96개)으로 진행된다. 에이전트 1명이 규칙 기반 봇 7명과 겨루며, DQN과 PPO를 PyTorch로 직접 구현해 학습시켰다.

연구 질문은 다음과 같다. 에이전트가 증강·아이템·경합 상황에 맞춰 운영(리롤 / 4코 / 9레벨 고밸류 라인, AD·AP 선택, 레벨업·리롤 타이밍, 연패)을 **스스로 바꾸도록 학습하는가**, 그리고 고정 전략 규칙 봇보다 나은가?

## 2. 핵심 설계 요약

### 행동 공간 (96개)

| 구성 요소 | 선택지 | 개수 |
|---|---|---|
| 레벨업 | 안 함 / 다음 레벨까지 XP 구매 | 2 |
| 리롤 기준 | 안 함 / 50 초과분만(슬로우롤) / 20까지 / 0까지(올인) | 4 |
| 주력 라인 × 캐리 유형 | 리롤·4코·고밸류 × AD·AP | 6 |
| 보드 운용 | 전력 / 연패 | 2 |

레벨업 2 × 리롤 기준 4 × 라인·캐리 6 × 보드 운용 2 = 96이다. 증강 선택, 아이템 조합, 회전초밥 선택은 phase별 행동 마스크로 처리한다.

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

### 상대 봇 5종과 로비

| 봇 | 주력 라인 | 운영 특징 |
|---|---|---|
| `reroll` | 리롤 | 레벨 6–7에서 슬로우롤, 딜템 우선 |
| `fourcost` | 4코 | 레벨 8 이후 20까지 리롤, 이자 유지 |
| `highvalue` | 고밸류 | 최대 이자, 레벨 9 전에는 리롤하지 않음 |
| `fasthv` | 고밸류(빠른 템포) | 1차 파일럿 정책의 행동 통계를 옮긴 메타 반영 봇 |
| `random` | 없음 | 유효 행동 중 무작위 |

- **기본 로비 (`default`)**: `reroll` 2, `fourcost` 2, `highvalue` 1, `fasthv` 2.
- **랜덤 로비 (`random`)**: 7자리를 라인 봇 4종에서 균등하게 뽑고, 50% 확률로 1자리를 `random`으로 바꾼다. 판마다 봇 파워에 로그정규 노이즈(σ = 0.1)를 준다.

## 3. 설치

```sh
uv sync
```

- Python 3.13을 사용한다(`.python-version`). uv가 관리한다.
- PyTorch는 CUDA 12.8 빌드(`cu128` 인덱스, `pyproject.toml`)로 설치된다.
- GPU 확인:

```sh
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

개발 환경(RTX 4060 8GB)에서는 `True NVIDIA GeForce RTX 4060`이 출력된다. `False`이면 학습과 평가는 CPU로 돈다.

## 4. 테스트

```sh
uv run pytest -q
```

2026-12-05 확인: `130 passed in 81.49s`.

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
uv run python scripts/train.py --algo {dqn,ppo} --seed <S> --reward {ranker,ranker_centered,symmetric} --lobby {default,random} --total-steps <N> --n-envs <N> --out runs/<name>
```

예시 (2차 파일럿 설정, 무거운 명령):

```sh
uv run python scripts/train.py --algo ppo --total-steps 3000000 --n-envs 8 --seed 0 --reward ranker --out runs/pilot2_ppo
```

주요 옵션: `--lr`, `--ent-coef`(PPO), `--eps-decay-frac`·`--train-every`(DQN), `--win-k`, `--eval-games`, `--device`. 결과는 `runs/<name>/`에 `config.json`, `train_log.csv`, `eval_curve.csv`, `checkpoints/step_<n>.pt`, `model.pt`로 저장된다.

### 5.3 평가

```sh
uv run python scripts/evaluate.py --policy <runs/<name>/model.pt | bot:reroll | bot:fourcost | bot:highvalue | bot:fasthv | bot:random> --lobby {default,fasthv,fourcost,highvalue,random,reroll} --games <N> --seed <S> --out results/eval/<tag>.csv
```

예시 (5판, 임시 경로에 저장해 동작을 확인):

```sh
uv run python scripts/evaluate.py --policy bot:reroll --games 5 --out <임시경로>.csv
```

결과 한 줄: `bot:reroll on default: 5 games, mean placement 6.600, top4 0.000, win 0.000, bot2 0.400`. 판별 CSV(`<tag>.csv`)와 결정 로그(`<tag>_decisions.csv`) 두 파일이 만들어진다. 1000판 평가는 파일럿과 같이 `--seed 12345 --games 1000`을 쓴다.

### 5.4 실험 일괄 실행 (작업 중)

```sh
powershell -File scripts/run_experiments.ps1 -Group <main|reward|lobby-gen|hp-min|hp-extra>
powershell -File scripts/run_experiments.ps1 -Group <그룹> -Mode eval
```

학습 큐와 평가 큐를 실행한다. 이미 `model.pt`나 평가 CSV가 있으면 건너뛰며, 콘솔 로그는 `runs/exp_logs/`에 남는다. 스크립트는 아직 커밋 전이다.

### 5.5 분석 (작성 예정)

`scripts/analyze.py`는 작성 예정이다. 행동 분석(라인 선택, 캐리 유형, 증강 등급별 결과)을 담당한다.

## 6. 리플레이 뷰어 (작업 중)

한 판을 브라우저에서 자동 재생하는 뷰어다. 외부 라이브러리를 쓰지 않는 HTML과 바닐라 JS로 만든다.

1. 기록: `scripts/record_game.py --policy <model.pt | bot:NAME> --seed N --lobby default --out viewer/replays/<name>.js` (작업 중)
2. 열기: `viewer/index.html`을 브라우저로 연다(`file://`로 열도록 결과를 `.js`로 저장한다).

설계는 `docs/superpowers/specs/2026-12-05-replay-viewer-design.md`를 따른다.

## 7. 결과 요약

<!-- RESULTS: Task 12 이후 채움 -->

> 본 실험 진행 중. 시드 5개 학습과 1000판 평가 결과는 Task 12 이후 이 자리에 채운다.

환경은 파일럿 세 차례로 다듬었다. 1차 파일럿(`results/pilot.md`, 3M 스텝)에서는 PPO와 DQN이 모두 고밸류 라인과 4-1 레벨 8의 단일 전략으로 수렴했다. 2차 파일럿(`results/pilot2.md`)에서는 메타 반영 봇(`fasthv`)을 넣었지만 PPO는 여전히 고밸류 덱 100%였다. 원인은 기물 수가 파워에 직접 들어가 생긴 템포 우위였다. 3차 파일럿(`results/pilot3.md`)에서 보드 파워 v3(기물 수 제외)로 바꾸자 DQN에서 증강·아이템·경합에 따른 조건부 라인 선택이 처음 나타났다. 다만 PPO는 리롤 단일 전략으로 붕괴했다. 세 파일럿 모두 시드 1개, 1000판 평가다.

## 8. 학습된 모델 (작성 예정)

`models/` 디렉터리와 GitHub Release 링크는 본 실험 후 추가한다.

## 9. 보고서 (작성 예정)

`report/report.pptx`는 본 실험 이후 작성한다.

## 10. 디렉터리 구조

```
pyproject.toml, uv.lock, .python-version
src/tftrl/
  config.py         # 모든 상수: 경제, 레벨표, 상점 확률, 풀 크기, 전투, 보상표
  units.py          # 기물 30종, 역할 6종
  items.py          # 재료 3종, 완성템 6종, 조합
  augments.py       # 증강 15종, 등급
  player.py         # 플레이어 상태, 경제, 상점, 리롤
  board.py          # 보드 파워 v3, 전열·시너지 계수
  combat.py         # 승률, 패배 피해, 전투 해결
  actions.py        # 행동 96개 인코딩, phase 마스크
  lobby.py          # 8인 로비, 스케줄, 순위
  bots.py           # 봇 5종, 기본·랜덤 로비
  env.py            # TFTEnv (관측, 보상, 에피소드 로그)
  vec_env.py        # 벡터화 환경
  stats.py          # 신뢰구간
  agents/           # networks.py (MLP, 마스크), dqn.py, ppo.py, common.py
scripts/
  train.py          # 학습 (DQN, PPO)
  evaluate.py       # 평가 (모델 또는 봇)
  balance_check.py  # 밸런스 검증
  benchmark_env.py  # 환경 처리량 측정
  run_experiments.ps1  # 실험 일괄 실행 (작업 중)
  analyze.py        # 분석 (작성 예정)
  record_game.py    # 리플레이 기록 (작업 중)
tests/              # 모듈별 test_*.py
results/            # balance_report.md, benchmark.md, pilot.md, pilot2.md, pilot3.md, eval/
docs/
  superpowers/specs/, superpowers/plans/
  research/         # 실제 TFT 조사 r1–r4
  related_work.md
runs/               # 학습 산출물 (.gitignore)
models/, figures/, report/, viewer/  # 작성 예정 또는 작업 중
```

## 11. 참고 문서

- 설계 문서: `docs/superpowers/specs/2026-12-04-tft-autobattler-rl-design.md`
- 구현 계획: `docs/superpowers/plans/2026-12-04-tft-autobattler-rl.md`
- 리플레이 뷰어 설계: `docs/superpowers/specs/2026-12-05-replay-viewer-design.md`
- 실제 TFT 조사: `docs/research/` (r1–r4)
- 관련 연구, 수치 근거, 참고문헌: `docs/related_work.md`
