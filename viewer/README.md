# 리플레이 뷰어

시뮬레이터 한 판을 게임처럼 재생하는 정적 웹 페이지. 외부 라이브러리 없음.

## 열기
`viewer/index.html`을 브라우저로 연다(더블클릭, file:// 그대로 동작). 위쪽 드롭다운에서 샘플을 고르거나 "파일 열기"로 `.js`/`.json` 리플레이를 연다.

- 재생/일시정지 `Space`, 장면 이동 `←`/`→`, 라운드 이동 `Shift+←`/`Shift+→` 또는 ⏮/⏭·슬라이더, 속도 0.5–4×
- 관전 대상: 오른쪽 위 선택 상자 또는 왼쪽 순위표의 행을 클릭
- URL 옵션: `?replay=<파일>&pid=<0-7>&round=<라운드 index>&kind=<장면 종류>&autoplay=1&speed=4&end=1`, `?selftest=1`(8명 × 모든 장면을 그려 보고 결과를 페이지 맨 아래에 출력)

## 리플레이 만들기
```
uv run python scripts/record_game.py --policy runs/<name>/model.pt --seed 12345 --out viewer/replays/<name>.js --title "제목" --desc "설명"
uv run python scripts/record_game.py --policy bot:fasthv --seed 7 --out viewer/replays/bot.js
```
`viewer/replays/index.js`(드롭다운 목록)는 자동으로 갱신된다. 시드는 `evaluate.py`의 게임 시드와 같다.

## 샘플 (본실험 모델, 기본 로비, CPU로 수십 판 기록해 고름)
| 파일 | 모델 | 시드 | 에이전트 순위 | 볼거리 |
|---|---|---|---|---|
| `a_dqn_top.js` | `models/main_dqn_ranker_seed1.pt` | 20012 | 1위 | 2-1부터 4코-AP 고정, 3-2 롤다운 후 13연승, 4-5에 27회 리롤 |
| `b_dqn_loss_streak.js` | 〃 | 20070 | 2위 | 6연승 중 3-6·3-7 연패 운영으로 연승을 끊고 84골드 모아 4-3 롤다운 |
| `c_dqn_s3_reroll_helper.js` | `models/main_dqn_ranker_seed3.pt` | 20008 | 1위 | 2-1 리롤 도우미 선택 직후 고밸류 → 리롤-AP 전환, 3-7 첫 3성, 4-1 19회 리롤, 4-5 리롤로 두 번째 3성, 8연승 |
| `d_ppo_contrast.js` | `models/main_ppo_ranker_seed1.pt` | 20021 | 1위 | 비교용 PPO: 4코-AP 9연승 |

(a)(b)의 seed1 DQN은 리롤 도우미를 고르지 않는다(시드 20000–20119에서 제시 79회, 선택 0회). 그래서 (c)는 리롤 도우미를 고르는 seed3 모델(`runs/main_dqn_s3_ranker/model.pt` 복사본)로 기록했다. 이 모델은 시드 20000–20059 60판 중 28판에서 리롤 도우미를 골랐다.
PPO는 시드 20000–20059 60판 모두 4코-AP로 끝났고, 스테이지 2 이후 연패 운영이나 리롤 도우미 선택이 한 번도 없었다.

## 화면
- 기물: 역할 = 도형(▲AD 딜러 ◆AP 딜러 ■AD 브루저 ⬟AP 브루저 ●순수 탱커 ⬢CC 탱커), 코스트 = 색, 별 = 사본 수(3장 2성, 9장 3성, 4·5코는 최대 2성). 이름은 가상 이름(`"{코스트}코 {역할}"`).
- 수치(골드·체력·보드 파워·승률·피해)는 모두 기록 값 그대로다. "보드"는 스냅샷(라운드 시작, 전투 직전), "보유 기물"은 구매·판매 이벤트로 실시간 갱신.
- 에이전트가 탈락해도 리플레이는 게임 끝까지 기록한다(나머지 7명 최종 순위 포함).
