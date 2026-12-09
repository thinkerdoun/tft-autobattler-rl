"""v1 재현 골든 데이터 생성·비교용 헬퍼. 골든 파일은 커밋 62e209f(v1 = 보드 파워 v3)에서
`uv run python tests/golden_v1.py`로 만들었다. ENV_VERSION=1에서 같은 값이 나와야 한다."""
import json
import pathlib

import numpy as np

from tftrl.bots import DEFAULT_LOBBY, LINE_BOT_NAMES, make_bots, sample_random_lobby
from tftrl.env import TFTEnv
from tftrl.lobby import Lobby

GOLDEN = pathlib.Path(__file__).parent / "data" / "v1_golden.json"


def _lobby_game(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    names = [LINE_BOT_NAMES[seed % 4]] + (DEFAULT_LOBBY if seed % 2 == 0 else sample_random_lobby(rng))
    lob = Lobby(make_bots(names), rng, bot_noise=0.1 if seed % 2 else 0.0)
    pl = lob.run_to_end()
    return {"names": names, "placements": {str(k): v for k, v in sorted(pl.items())},
            "end": [lob.stage, lob.round],
            "players": [[p.hp, p.gold, p.level, p.xp, p.streak, int(p.copies.sum()), len(p.items),
                         len(p.components), [a.id for a, _ in p.augments]] for p in lob.players]}


def _env_episode(seed: int) -> dict:
    env = TFTEnv(lobby="default" if seed % 2 == 0 else "random", seed=seed)
    obs, info = env.reset()
    rng = np.random.default_rng(seed + 1000)
    total, n = float(obs.sum()), 0
    while True:
        a = int(rng.choice(np.flatnonzero(info["action_mask"])))
        obs, r, term, _, info = env.step(a)
        total += float(obs.sum())
        n += 1
        if term:
            break
    return {"placement": info["placement"], "steps": n, "obs_sum": round(total, 3), "reward": r}


def compute() -> dict:
    return {"lobby": [_lobby_game(s) for s in range(8)], "env": [_env_episode(s) for s in range(4)]}


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(compute(), ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", GOLDEN)
