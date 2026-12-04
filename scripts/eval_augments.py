"""증강 선택 평가: evaluate.py와 같은 판 집합(같은 seed·로비·판 수)을 다시 돌려, 에이전트에게 제시된 증강 3개와 고른 증강을
게임당 1행으로 쓴다 (evaluate.py 결정 로그에는 제시 목록이 없다).

    uv run python scripts/eval_augments.py --policy runs/<run>/model.pt [--lobby default] [--games 1000] [--seed 12345]
    # 기본 출력: results/eval/<run>__augments.csv  (bot:<name>이면 results/eval/bot_<name>__augments.csv)

열: game, seed, placement, 그리고 증강 라운드 k ∈ {21, 32, 42}(2-1 / 3-2 / 4-2)마다
- offers_k: 제시된 증강 이름 3개 (;구분, 제시 순서 = 행동 index 0..2)
- tier_k: 제시 등급 (0 실버, 1 골드, 2 프리즘)
- chosen_k: 고른 증강 이름. 그 라운드 전에 탈락했으면 세 칸 모두 빈칸.
판 결과(placement)는 evaluate.py와 같다(같은 정책·seed, 기록만 추가). src·evaluate.py는 고치지 않고 evaluate.game_row만
이 프로세스 안에서 감싼다. 제시 목록은 Lobby.augment_offers(모든 플레이어의 제시 기록), 고른 index는 에이전트 결정 로그의
AUGMENT 행동이다.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from tftrl import config  # noqa: E402
from tftrl.actions import Phase  # noqa: E402
from tftrl.augments import AUGMENTS  # noqa: E402
from tftrl.bots import LOBBIES  # noqa: E402
from tftrl.logging_utils import CSVLogger  # noqa: E402

ROUNDS = [(2, 1), (3, 2), (4, 2)]
FIELDS = ["game", "seed", "placement"] + [f"{p}_{s}{r}" for s, r in ROUNDS for p in ("offers", "tier", "chosen")]
NAME = {a.id: a.name for a in AUGMENTS}

_orig_row = ev.game_row


def augment_cells(lobby) -> dict:
    """에이전트(pid = players[0].pid)의 증강 라운드별 제시·등급·선택."""
    pid = lobby.players[0].pid
    offers = {(o["stage"], o["round"]): o for o in lobby.augment_offers if o["pid"] == pid}
    chosen = {(e["stage"], e["round"]): e["action"] for e in lobby.log if e["phase"] == Phase.AUGMENT.name}
    row = {}
    for s, r in ROUNDS:
        o, a = offers.get((s, r)), chosen.get((s, r))
        ok = o is not None and a is not None
        row[f"offers_{s}{r}"] = ";".join(NAME[i] for i in o["offers"]) if ok else ""
        row[f"tier_{s}{r}"] = o["tier"] if ok else ""
        row[f"chosen_{s}{r}"] = NAME[o["offers"][a]] if ok else ""
    return row


def _row(env, info):
    return {**_orig_row(env, info), **augment_cells(env.lobby)}


def default_out(policy: str) -> Path:
    if policy.startswith("bot:"):
        return Path("results/eval") / f"bot_{policy[4:]}__augments.csv"
    return Path("results/eval") / f"{Path(policy).parent.name}__augments.csv"


def run(policy: str, lobby: str, games: int, seed: int, win_k: float, batch: int, device) -> list[dict]:
    ev.game_row = _row
    try:
        act = ev.make_policy(policy, device)
        rows, _ = ev.play_games(act, games, seed, {"lobby": lobby, "win_k": win_k}, batch=batch, keep_decisions=False)
    finally:
        ev.game_row = _orig_row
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
    ap.add_argument("--out", default=None, help="기본: results/eval/<run>__augments.csv")
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else default_out(args.policy)
    t0 = time.time()
    rows = run(args.policy, args.lobby, args.games, args.seed, args.win_k, args.batch, args.device)
    with CSVLogger(out, FIELDS) as w:
        for row in rows:
            w.log(row)
    n42 = sum(r["chosen_42"] != "" for r in rows)
    print(f"{args.policy} on {args.lobby}: {len(rows)} games ({n42} reached 4-2), {time.time() - t0:.1f}s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
