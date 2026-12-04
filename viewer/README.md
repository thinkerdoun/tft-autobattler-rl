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

## 샘플 (`runs/pilot3_dqn/model.pt`, 3차 파일럿 DQN, 기본 로비)
| 파일 | 시드 | 에이전트 순위 | 볼거리 |
|---|---|---|---|
| `a_top_4cost.js` | 12356 | 1위 | 2-2부터 16연승, 3-3에 4코-AP 전환 후 여러 번 롤다운. 증강 큰 그림·상징(프리즘)·약화 |
| `b_loss_streak.js` | 12428 | 4위 | 2-1 연패 운영 → 2-6~3-6 6연패, 3-2 패배의 미학, 80골드 모아 3-5 롤다운 |
| `c_reroll_helper.js` | 12372 | 1위 | 2-1 리롤 도우미 → 끝까지 리롤-AP, 4-2 27회 리롤로 3성 2개, 12연승 |

## 화면
- 기물: 역할 = 도형(▲AD 딜러 ◆AP 딜러 ■AD 브루저 ⬟AP 브루저 ●순수 탱커 ⬢CC 탱커), 코스트 = 색, 별 = 사본 수(3장 2성, 9장 3성, 4·5코는 최대 2성). 이름은 가상 이름(`"{코스트}코 {역할}"`).
- 수치(골드·체력·보드 파워·승률·피해)는 모두 기록 값 그대로다. "보드"는 스냅샷(라운드 시작, 전투 직전), "보유 기물"은 구매·판매 이벤트로 실시간 갱신.
- 에이전트가 탈락해도 리플레이는 게임 끝까지 기록한다(나머지 7명 최종 순위 포함).
