"""경합 평가: evaluate.py와 같은 판 집합(같은 seed·로비·판 수)을 다시 돌려, 라운드 결정 시점의 라인 경합을 게임당 1행으로 쓴다.

    uv run python scripts/eval_contention.py --policy runs/<run>/model.pt [--lobby default] [--games 1000] [--seed 12345]
    # 기본 출력: results/eval/<run>__contention.csv  (bot:<name>이면 results/eval/bot_<name>__contention.csv)

열: game, seed, placement, 그리고 체크포인트 k ∈ {32, 41, 51}마다
- others_line_k: k 라운드(3-2 / 4-1 / 5-1) 이후 첫 라운드 결정 시점, 에이전트를 뺀 생존자의 현재 라인(0..5 = 종류×AD/AP)별 인원 (;구분 6칸)
- chosen_line_k: 그 결정에서 에이전트가 고른 라인 (0..5). 그 전에 탈락했으면 두 칸 모두 빈칸.
판 결과(placement)는 evaluate.py와 같다(같은 정책·seed, 기록만 추가). evaluate.py·src는 고치지 않고 Lobby.apply_agent_action을
이 프로세스 안에서만 감싼다(3차 파일럿 스크래치 래퍼와 같은 방식).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from tftrl import config  # noqa: E402
from tftrl.actions import Phase, decode_round  # noqa: E402
from tftrl.bots import LOBBIES  # noqa: E402
from tftrl.lobby import Lobby  # noqa: E402
from tftrl.logging_utils import CSVLogger  # noqa: E402

CHECKPOINTS = [(3, 2), (4, 1), (5, 1)]
FIELDS = ["game", "seed", "placement"] + [f"{p}_line_{s}{r}" for s, r in CHECKPOINTS for p in ("others", "chosen")]


def _record(lobby: Lobby, a: int) -> None:
    """에이전트 라운드 결정 직전에, 아직 기록 안 한 체크포인트 중 지난 것들을 기록."""
    if lobby._pending is None or lobby._pending[0] != Phase.ROUND:
        return
    rec = lobby.__dict__.setdefault("_contention", {})
    now = (lobby.stage, lobby.round)
    for cp in CHECKPOINTS:
        if cp not in rec and now >= cp:
            counts = [0] * 6
            for q in lobby.players[1:]:
                if q.alive:
                    counts[q.line] += 1
            rec[cp] = (";".join(map(str, counts)), decode_round(int(a)).line)


_orig_apply = Lobby.apply_agent_action


def _apply(self, a):
    _record(self, a)
    return _orig_apply(self, a)


_orig_row = ev.game_row


def _row(env, info):
    row = _orig_row(env, info)
    rec = getattr(env.lobby, "_contention", {})
    for s, r in CHECKPOINTS:
        others, chosen = rec.get((s, r), ("", ""))
        row[f"others_line_{s}{r}"], row[f"chosen_line_{s}{r}"] = others, chosen
    return row


def default_out(policy: str) -> Path:
    if policy.startswith("bot:"):
        return Path("results/eval") / f"bot_{policy[4:]}__contention.csv"
    return Path("results/eval") / f"{Path(policy).parent.name}__contention.csv"


def run(policy: str, lobby: str, games: int, seed: int, win_k: float, batch: int, device) -> list[dict]:
    Lobby.apply_agent_action, ev.game_row = _apply, _row
    try:
        act = ev.make_policy(policy, device)
        rows, _ = ev.play_games(act, games, seed, {"lobby": lobby, "win_k": win_k}, batch=batch, keep_decisions=False)
    finally:
        Lobby.apply_agent_action, ev.game_row = _orig_apply, _orig_row
    return [{k: r[k] for k in FIELDS} for r in rows]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy", required=True, help="runs/<name>/model.pt 또는 bot:<name>")
    ap.add_argument("--lobby", default="default", choices=sorted(LOBBIES))
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--win-k", type=float, default=config.WIN_K)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None, help="기본: cuda 가능하면 cuda")
    ap.add_argument("--out", default=None, help="기본: results/eval/<run>__contention.csv")
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else default_out(args.policy)
    t0 = time.time()
    rows = run(args.policy, args.lobby, args.games, args.seed, args.win_k, args.batch, args.device)
    with CSVLogger(out, FIELDS) as w:
        for row in rows:
            w.log(row)
    n51 = sum(r["others_line_51"] != "" for r in rows)
    print(f"{args.policy} on {args.lobby}: {len(rows)} games ({n51} reached 5-1), {time.time() - t0:.1f}s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
