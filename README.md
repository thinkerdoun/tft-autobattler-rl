# TFT식 8인 로비 오토배틀러 — DQN · PPO 강화학습 에이전트

강화학습개론 최종 프로젝트 (서강대, 1인). 저장소: https://github.com/thinkerdoun/tft-autobattler-rl

> **상태: 완료.** 본 실험(41개 run, 1000판 평가), 행동 분석, 리플레이 뷰어, 보고서가 모두 끝났다. 학습된 모델은 [GitHub Release v1.0](https://github.com/thinkerdoun/tft-autobattler-rl/releases/tag/v1.0)에 있다.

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

2026-12-05 확인: `154 passed in 44.58s`.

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

결과 한 줄: `bot:reroll on default: 5 games, mean placement 6.600, top4 0.000, win 0.000, bot2 0.400`. 판별 CSV(`<tag>.csv`)와 결정 로그(`<tag>_decisions.csv`) 두 파일이 만들어진다. 1000판 평가는 `--seed 12345 --games 1000`을 쓴다(본 실험과 같은 판 집합).

### 5.4 실험 일괄 실행

`scripts/run_experiments.ps1`은 학습 큐와 평가 큐를 실행한다. 그룹은 `main`, `reward`, `lobby-gen`, `hp-min`, `hp-extra`, `bots`다. 쉼표로 여러 그룹을 한 큐로 묶을 수 있고, `-Parallel`(기본 4)로 동시 실행 수를 정한다.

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

### 5.6 재현 순서

설치(`uv sync`) → 테스트(`uv run pytest -q`) → 밸런스 검증(`balance_check.py`) → 실험(`run_experiments.ps1`의 학습 → `-Mode eval`, 봇은 `-Group bots -Mode eval`) → 경합·증강 평가(`eval_contention.py`, `eval_augments.py`) → 분석(`analyze.py`) → 보고서 생성(`scripts/make_report.py`, `report/report.pptx`). 학습 결과 체크포인트는 `runs/`에 쓰이며 커밋하지 않는다. 학습된 모델은 Release에서 받을 수 있다(§8).

## 6. 리플레이 뷰어

한 판을 브라우저에서 자동 재생하는 뷰어다. 외부 라이브러리를 쓰지 않는 HTML과 바닐라 JS로 만든다.

### 기록

```sh
uv run python scripts/record_game.py --policy models/main_dqn_ranker_seed3.pt --seed 20008 --out viewer/replays/c_dqn_s3_reroll_helper.js --title "제목" --desc "설명"
uv run python scripts/record_game.py --policy bot:fasthv --seed 7 --out viewer/replays/bot.js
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

본 실험은 DQN 5시드, PPO 5시드(ranker 기본 설정)와 설정 변형(보상, 로비, 하이퍼파라미터)으로 41개 run을 학습하고, 각 run을 기본 로비 1000판으로 평가했다. 평균 등수는 낮을수록 좋다(1 = 1등). 전체 수치와 해석은 [`results/summary.md`](results/summary.md), 실행 기록은 [`results/experiments.md`](results/experiments.md)에 있다.

### 7.1 연구 질문 판정

**DQN: 부분적으로 그렇다.** 아이템과 경합에 맞춘 캐리 유형 선택은 5개 시드 모두에서 보인다. 증강에 맞춘 라인 전환은 리롤 도우미 하나에서만, 그 증강을 고르는 4개 시드에서 보인다. **PPO: 아니다.** 모든 run이 한 라인에 고정됐다. 증강 선택도 그 고정 라인을 따라간 결과다.

| 근거 | DQN (시드 5) | PPO (시드 5) |
|---|---|---|
| 증강 → 라인 (리롤 도우미 획득 전후 이중차분) | **+9.7 ± 6.1%p** (시드 4개). 획득 전 초과분 +3.5 ± 3.8%p로 0과 구별되지 않음 | +4.3 ± 9.7%p, 뚜렷하지 않음 |
| 아이템 → 캐리 유형 (첫 회전초밥 전 2-1~2-3) | AP 재료 ≥ 2×AD일 때 AP 캐리 비율이 **+28.2 ± 8.2%p** 높음. 5개 시드 모두 양수 | 시드마다 한쪽에 고정(차이 0%p) |
| 아이템 → 캐리 유형 (2-1 이후 전체) | +55.0 ± 12.0%p, 5개 시드 모두 양수 | +3.3 ± 9.2%p, 뚜렷하지 않음 |
| 경합 → 캐리 유형 (5-1, 같은 종류 안에서 덜 붐비는 AD/AP) | AP가 붐빌 때 65.2 ± 13.5%, AD가 붐빌 때 76.3 ± 19.1%를 덜 붐비는 쪽으로 고름. **두 경우 모두 50%보다 높음** | 40 ± 68% / 60 ± 68%, 뚜렷하지 않음 |

- 증강 판정은 시드별로 읽어야 한다. DQN s1은 리롤 도우미가 600번 제시됐는데 한 번도 고르지 않았다. 그래서 그 시드는 CI에서 뺐다. 저장한 "최고 DQN"(`main_dqn_ranker_seed1`, 3.289등)이 바로 이 증강을 쓰지 않는 시드다. 증강 행동을 보여 주는 리플레이는 seed3 모델로 기록했다.
- 위험 관리(고점 1등 / 망한 판 7·8등 회피)는 학습되지 않았다. DQN에서 증강 등급 합(≥3 vs ≤1)에 따른 1등 비율은 12.0 ± 2.0% vs 13.4 ± 2.9%, 뚜렷하지 않다.
- 경합은 캐리 유형 수준에서만 확인된다. 라인 **종류** 수준의 경합 반응은 랜덤 로비에서 따로 봤고, 그 결과는 약하다(랜덤 로비 학습 DQN 3개 중 2개 시드에서만 반응이 보인다).

### 7.2 DQN vs PPO, 봇 대비 위치 (기본 로비, 1000판)

| 정책 | 평균 등수 | 4등 이내 | 1등 | 7·8등 |
|---|---|---|---|---|
| DQN (ranker, 시드 5) | **3.551 ± 0.240** | 71.5 ± 6.1% | 12.2 ± 2.6% | 8.9 ± 3.7% |
| PPO (ranker, 시드 5) | 3.962 ± 0.631 | 61.1 ± 13.8% | 11.0 ± 3.0% | 12.6 ± 7.7% |
| 빠른고밸류봇 (최강 봇) | 4.027 ± 0.155 | 57.2 ± 3.1% | **23.5 ± 2.6%** | 24.1 ± 2.7% |
| 4코봇 | 4.182 ± 0.123 | 55.4 ± 3.1% | 8.6 ± 1.7% | 15.0 ± 2.2% |
| 리롤봇 | 4.669 ± 0.128 | 46.2 ± 3.1% | 7.7 ± 1.7% | 23.3 ± 2.6% |
| 고밸류봇 | 5.962 ± 0.133 | 23.3 ± 2.6% | 6.0 ± 1.5% | 52.7 ± 3.1% |
| 랜덤봇 | 7.707 ± 0.036 | 0.1% | 0.0% | 96.0% |

- DQN의 평균 등수는 가장 강한 봇보다 좋다(3.55 ± 0.24 vs 4.03 ± 0.16, CI가 겹치지 않음). 다만 DQN은 "꾸준한 순방형"(4등 이내 71.5%), 빠른고밸류봇은 "고점·저점형"(1등 23.5%, 7·8등 24.1%)이다. 그래서 "봇보다 낫다"는 평균 등수와 4등 이내 기준으로만 쓴다.
- DQN과 PPO의 평균 등수 차이는 CI가 겹쳐 뚜렷하지 않다. PPO는 시드 간 편차가 크다(3.28–4.67). 그 성적은 어느 라인에 고정됐는지로 거의 정해진다.
- 학습 곡선(`figures/fig_learning_curves.png`): DQN은 4M 스텝에서도 좋아지는 중이다. PPO는 2M 이후 거의 평탄하다.

### 7.3 설정 비교 (기본 로비, 시드 평균 ± 95% CI)

| 그룹 | 설정 | 시드 수 | 평균 등수 |
|---|---|---:|---|
| main | DQN, ranker | 5 | 3.551 ± 0.240 |
| main | PPO, ranker | 5 | 3.962 ± 0.631 |
| reward | DQN, symmetric | 5 | 3.416 ± 0.192 |
| hp-extra | DQN, ranker_centered | 5 | 3.516 ± 0.355 |
| lobby-gen | DQN, 랜덤 로비 학습 | 3 | 3.895 ± 0.312 |
| hp-min | DQN, eps_decay_frac 0.1 | 3 | 3.484 ± 0.473 |
| hp-extra | DQN, lr 3e-4 | 3 | 4.027 ± 0.301 |
| hp-min | PPO, ent_coef 0.03 | 3 | 4.180 ± 1.906 |
| hp-min | PPO, ent_coef 0.05 | 3 | 3.941 ± 0.545 |
| hp-extra | PPO, lr 1e-3 | 3 | 3.851 ± 1.085 |
| hp-extra | PPO, lr 1e-4 | 3 | 4.561 ± 1.795 |

- 보상 방식(랭커식 vs 대칭)은 CI가 겹쳐 뚜렷한 차이가 없다.
- 3시드 설정은 CI가 넓다(t(df=2) = 4.303). PPO는 설정과 관계없이 시드 간 편차가 크다.
- 랜덤 로비로 학습한 DQN은 랜덤 로비 평가에서도 기본 로비 학습 DQN보다 좋지 않다(3.63 vs 3.46).

### 7.4 그림

![주요 결과: 기본 로비 평균 등수](figures/fig_main_bars.png)

![결정 시점 조건부 분석](figures/fig_decision_time_conditioning.png)

![학습 곡선](figures/fig_learning_curves.png)

## 8. 학습된 모델

학습된 모델 12개는 [GitHub Release v1.0](https://github.com/thinkerdoun/tft-autobattler-rl/releases/tag/v1.0)에서 받는다. 저장소 `models/`에도 같은 파일이 있다. 각 파일은 그룹·설정·시드별로 기본 로비 평균 등수가 가장 좋은 run을 골라 복사한 것이다(`main_dqn_ranker_seed3.pt`만 리플레이 샘플용으로 추가했다).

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

모델로 평가하고 리플레이를 기록하는 예:

```sh
uv run python scripts/evaluate.py --policy models/main_dqn_ranker_seed1.pt --lobby default --games 1000 --seed 12345 --out results/eval/my_run.csv
uv run python scripts/record_game.py --policy models/main_dqn_ranker_seed3.pt --seed 20008 --out viewer/replays/my_replay.js
```

## 9. 보고서

- [`report/report.pptx`](report/report.pptx): 발표·제출용 슬라이드(16:9)
- [`report/report.pdf`](report/report.pdf): PDF 버전

## 10. 디렉터리 구조

```
pyproject.toml, uv.lock, .python-version
src/tftrl/
  config.py         # 모든 상수: 경제, 레벨표, 상점 확률, 풀 크기, 전투, 보상표
  units.py          # 기물 30종, 역할 6종
  items.py          # 재료 3종, 완성템 6종, 조합
  augments.py       # 증강 15종, 등급
  pool.py           # 공유 기물 풀, 상점 추첨, 재료 추첨
  player.py         # 플레이어 상태, 경제, 상점, 리롤
  board.py          # 보드 파워 v3, 전열·시너지 계수
  combat.py         # 승률, 패배 피해, 전투 해결
  actions.py        # 행동 96개 인코딩, phase 마스크
  lobby.py          # 8인 로비, 스케줄, 순위
  bots.py           # 봇 5종, 기본·랜덤 로비
  env.py            # TFTEnv (관측, 보상, 에피소드 로그)
  vec_env.py        # 벡터화 환경
  replay.py         # 리플레이 기록 (뷰어용 JSON·JS)
  logging_utils.py  # 학습·평가 CSV·JSON 기록
  stats.py          # 신뢰구간
  agents/           # networks.py (MLP, 마스크), dqn.py, ppo.py, common.py
scripts/
  train.py          # 학습 (DQN, PPO)
  evaluate.py       # 평가 (모델 또는 봇)
  balance_check.py  # 밸런스 검증
  benchmark_env.py  # 환경 처리량 측정
  run_experiments.ps1  # 실험 일괄 실행 (학습·평가 큐)
  eval_contention.py   # 결정 시점 라인 경합 기록
  eval_augments.py     # 제시·선택 증강 기록
  analyze.py        # 분석: 그림·표·results/summary.md
  record_game.py    # 리플레이 기록 (viewer/replays/*.js)
  make_report.py    # 보고서 pptx 생성
tests/              # 모듈별 test_*.py
results/            # balance_report.md, benchmark.md, pilot*.md, summary.md, experiments.md, eval/
figures/            # 그림 (fig_*.png), 표 (tab_*.md)
models/             # 학습된 모델 12개 (Release v1.0과 같음)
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
- 실제 TFT 조사: `docs/research/` (r1–r4)
- 결과 요약: `results/summary.md`, 실행 기록: `results/experiments.md`
- 관련 연구, 수치 근거, 참고문헌: `docs/related_work.md`

