"""한 판을 리플레이로 기록해 뷰어(viewer/index.html)용 .js 파일로 저장하고 viewer/replays/index.js 목록을 갱신한다.

    uv run python scripts/record_game.py --policy runs/pilot3_dqn/model.pt --seed 12345 --out viewer/replays/top.js
    uv run python scripts/record_game.py --policy bot:fasthv --seed 7 --out viewer/replays/bot.js --json

시드는 evaluate.py의 게임 시드(--seed + game)와 같은 의미: 같은 시드·정책이면 evaluate.py와 같은 판이 나온다.
출력은 `window.REPLAY = {...};` (file://로 열 때 fetch CORS 문제 회피). --json이면 같은 내용의 .json도 쓴다.
모델 추론은 기본 CPU (--device로 변경).
"""
import argparse
import json
import re
import sys
from pathlib import Path

from tftrl.bots import LOBBIES
from tftrl.replay import make_policy, record_game

INDEX_RE = re.compile(r"window\.REPLAY_INDEX\s*=\s*(\[.*\]);?\s*$", re.S)


def update_index(out: Path, title: str, desc: str) -> Path:
    """out과 같은 폴더의 index.js에 {file, title, desc} 항목을 추가(같은 파일이면 교체)."""
    index = out.parent / "index.js"
    entries = []
    if index.is_file():
        m = INDEX_RE.search(index.read_text(encoding="utf-8"))
        if m:
            entries = json.loads(m.group(1))
    entries = [e for e in entries if e["file"] != out.name] + [{"file": out.name, "title": title, "desc": desc}]
    index.write_text("window.REPLAY_INDEX = " + json.dumps(entries, ensure_ascii=False, indent=1) + ";\n",
                     encoding="utf-8")
    return index


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy", required=True, help="runs/<name>/model.pt 또는 bot:<name>")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lobby", default="default", choices=sorted(LOBBIES))
    ap.add_argument("--out", required=True, help="viewer/replays/<name>.js")
    ap.add_argument("--name", default=None, help="에이전트 표시 이름 (기본: 모델 폴더 이름 또는 bot:<name>)")
    ap.add_argument("--title", default=None, help="뷰어 목록 제목 (기본: 파일 이름)")
    ap.add_argument("--desc", default="", help="뷰어 목록 설명")
    ap.add_argument("--json", action="store_true", help="같은 내용의 .json도 저장")
    ap.add_argument("--no-index", action="store_true", help="index.js를 갱신하지 않음")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    name = args.name or (args.policy if args.policy.startswith("bot:") else Path(args.policy).parent.name)
    rep = record_game(make_policy(args.policy, args.device), seed=args.seed, lobby=args.lobby, policy_name=name)
    rep["meta"]["title"] = args.title or Path(args.out).stem
    rep["meta"]["desc"] = args.desc
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(rep, ensure_ascii=False, separators=(",", ":"))
    out.write_text("window.REPLAY = " + text + ";\n", encoding="utf-8")
    if args.json:
        out.with_suffix(".json").write_text(text, encoding="utf-8")
    if not args.no_index:
        update_index(out, rep["meta"]["title"], args.desc)
    pl = rep["result"]["placements"]
    print(f"{args.policy} seed {args.seed}: agent placement {pl[0]}, {len(rep['rounds'])} rounds, "
          f"{out.stat().st_size / 1024:.0f} KB -> {out}")


if __name__ == "__main__":
    sys.exit(main())
