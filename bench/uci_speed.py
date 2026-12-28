"""Nodes and nodes per second of a UCI engine on a few positions, one clock move each.

    python bench/uci_speed.py --movetime 3000 [--option Name=value ...] -- ENGINE [ARGS...]

Any engine that speaks UCI: ours and Lc0 are timed by the same stopwatch, the
engine's own, from its last `info` line before `bestmove`.
"""

from __future__ import annotations

import argparse
import re
import subprocess

POSITIONS = {
    "start": "startpos",
    "middlegame": "fen r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 4 8",
    "rook ending": "fen 8/5pk1/6p1/R6p/7P/6P1/r4PK1/8 b - - 0 40",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--movetime", type=int, default=3000)
    ap.add_argument("--option", action="append", default=[])
    ap.add_argument("engine", nargs="+")
    args = ap.parse_args()

    eng = subprocess.Popen(args.engine, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def say(line: str) -> None:
        eng.stdin.write(line + "\n")
        eng.stdin.flush()

    def until(word: str) -> list[str]:
        lines = []
        while True:
            line = eng.stdout.readline()
            if not line:
                raise SystemExit(f"the engine stopped before {word}")
            lines.append(line.strip())
            if line.startswith(word):
                return lines

    say("uci")
    until("uciok")
    for opt in args.option:
        name, value = opt.split("=", 1)
        say(f"setoption name {name} value {value}")
    say("isready")
    until("readyok")
    for label, pos in POSITIONS.items():
        for attempt in ("first", "again"):  # the second search finds the first one's work
            say(f"position {pos}")
            say(f"go movetime {args.movetime}")
            info = [l for l in until("bestmove") if l.startswith("info") and " nodes " in l]
            last = info[-1] if info else ""
            nodes = re.search(r" nodes (\d+)", last)
            nps = re.search(r" nps (\d+)", last)
            print(f"{label:12s} {attempt:6s} nodes {nodes.group(1) if nodes else '?':>9s}  "
                  f"nps {nps.group(1) if nps else '?':>8s}", flush=True)
    say("quit")
    eng.wait(timeout=20)


if __name__ == "__main__":
    main()
