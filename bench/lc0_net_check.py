"""Check `chessbot.lc0_net` against Lc0 itself.

For a set of positions, ask Lc0 for its priors and root value at one node and
compare them with what the adapter gets from the same network exported to
ONNX. Agreement here is what makes "Lc0's network in our search" mean what it
says.

    lc0 leela2onnx --input=NET.pb.gz --output=NET.onnx
    python bench/lc0_net_check.py --weights NET.pb.gz --onnx NET.onnx

Positions: random games from the start (real history, both colours, castling
on the way) and a few FENs chosen for what random play rarely reaches:
promotions for both sides, a high halfmove clock, castling rights for one side
only. FEN positions also check the history fill.
"""

from __future__ import annotations

import argparse
import random
import re
import subprocess

import numpy as np

import chessbot_core as cc
import engines
from chessbot.lc0_net import Lc0Net

FENS = [
    # promotions, with and without capture, for White and for Black
    "r1b2rk1/1P3ppp/8/8/8/8/5PPP/4R1K1 w - - 0 30",
    "6k1/5ppp/8/8/8/8/1p3PPP/R1B3K1 b - - 0 30",
    "n3k3/1P6/8/8/8/8/6p1/4K2N w - - 0 40",
    "n3k3/1P6/8/8/8/8/6p1/4K2N b - - 0 40",
    # a queen on the seventh rank moving to the eighth: the plain entry, not a promotion
    "4k3/1Q6/8/8/8/8/6q1/4K3 w - - 3 50",
    "4k3/1Q6/8/8/8/8/6q1/4K3 b - - 3 50",
    # castling: both, one side only, and rights for the opponent only
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 6 9",
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R b KQkq - 6 9",
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w Kq - 6 9",
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R b Qk - 6 9",
    # a rook on e1 with the king elsewhere: e1h1 as an ordinary move
    "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 10 30",
    # a high halfmove clock
    "8/5k2/8/3R4/8/3r4/5K2/8 w - - 80 90",
    "8/5k2/8/3R4/8/3r4/5K2/8 b - - 57 90",
]

LINE = re.compile(r"info string (\S+)\s+\(\s*\d+\s*\).*?\(P:\s*([\d.]+)%\).*?\(V:\s*(-?[\d.]+|-\.-+)\)")


def lc0_reference(lc0: str, weights: str, positions: list[str]) -> list[tuple[dict, float]]:
    """Lc0's priors (percent, by UCI move) and root value for each position."""
    script = [
        "setoption name VerboseMoveStats value true",
        "setoption name PolicyTemperature value 1.0",
        "setoption name Threads value 1",
    ]
    for p in positions:
        script += ["ucinewgame", f"position {p}", "go nodes 1"]
    script.append("quit")
    # Lc0 answers each `go` before it reads the next line only if it is given
    # the time; feeding the lines through a pipe and waiting for the bestmove
    # keeps the two in step.
    proc = subprocess.Popen([lc0, f"--weights={weights}"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    out = []
    for line in script:
        proc.stdin.write(line + "\n")
        proc.stdin.flush()
        if line.startswith("go"):
            priors, value = {}, None
            while True:
                reply = proc.stdout.readline()
                if not reply or reply.startswith("bestmove"):
                    break
                if m := LINE.search(reply):
                    if m.group(1) == "node":
                        value = float(m.group(3))
                    else:
                        priors[m.group(1)] = float(m.group(2))
            out.append((priors, value))
    proc.wait(timeout=30)
    return out


def random_games(games: int, plies: int, seed: int) -> list[tuple[str, cc.Position]]:
    """Positions along random games from the start, as `(uci position, position)`."""
    rng = random.Random(seed)
    out = []
    for _ in range(games):
        pos, moves = cc.Position(), []
        for ply in range(plies):
            legal = pos.legal_moves()
            if not legal or pos.outcome() is not None:
                break
            # Prefer castling when it is there, so both kinds turn up.
            castles = [m for m in legal if m in ("e1g1", "e1c1", "e8g8", "e8c8")]
            mv = rng.choice(castles) if castles and rng.random() < 0.5 else rng.choice(legal)
            if ply >= 4 and rng.random() < 0.25:
                out.append((f"startpos moves {' '.join(moves)}", pos))
            moves.append(mv)
            pos = pos.after(mv)
    return out


def king_square(pos: cc.Position) -> str:
    """The square of the side to move's king."""
    board = pos.fen().split()[0]
    target = "K" if pos.fen().split()[1] == "w" else "k"
    for rank, row in zip("87654321", board.split("/")):
        file = 0
        for ch in row:
            if ch.isdigit():
                file += int(ch)
            else:
                if ch == target:
                    return "abcdefgh"[file] + rank
                file += 1
    raise ValueError("no king")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True, help="the Lc0 network file")
    ap.add_argument("--onnx", required=True, help="the same network from `lc0 leela2onnx`")
    ap.add_argument("--lc0", default="lc0")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--plies", type=int, default=80)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    cases = random_games(args.games, args.plies, args.seed)
    cases += [(f"fen {f}", cc.Position.from_fen(f)) for f in FENS]
    reference = lc0_reference(engines.find("lc0") if args.lc0 == "lc0" else args.lc0, args.weights,
                              [c[0] for c in cases])
    net = Lc0Net(args.onnx)

    worst_p, worst_v, checked, castles, promotions = 0.0, 0.0, 0, 0, 0
    for (name, pos), (priors, value) in zip(cases, reference):
        legal = pos.legal_moves()
        if not legal or not priors:
            continue
        logits, values = net(np.asarray(pos.encode())[None])
        z = np.array([logits[0, pos.policy_index(m)] for m in legal], np.float64)
        p = np.exp(z - z.max())
        p = 100.0 * p / p.sum()
        # Lc0 prints castling as the king taking its rook.
        for rook, king in (("e1h1", "e1g1"), ("e1a1", "e1c1"), ("e8h8", "e8g8"), ("e8a8", "e8c8")):
            if rook in priors and rook not in legal:
                priors[king] = priors.pop(rook)
        if set(priors) != set(legal):
            raise SystemExit(f"{name}: Lc0 lists {sorted(set(priors) ^ set(legal))} differently")
        dp = max(abs(p[i] - priors[m]) for i, m in enumerate(legal))
        dv = abs(float(values[0]) - value)
        king = "e1" if pos.fen().split()[1] == "w" else "e8"
        castles += sum(m in (king + "g" + king[1], king + "c" + king[1]) for m in legal
                       if king_square(pos) == king)
        promotions += sum(len(m) == 5 for m in legal)
        if dp > 0.25 or dv > 0.01:
            print(f"MISMATCH {name}\n  prior off by {dp:.2f} points, value by {dv:.4f}")
            for i, m in sorted(enumerate(legal), key=lambda t: -abs(p[t[0]] - priors[t[1]]))[:4]:
                print(f"    {m}: ours {p[i]:.2f}%  lc0 {priors[m]:.2f}%")
        worst_p, worst_v, checked = max(worst_p, dp), max(worst_v, dv), checked + 1
    print(f"{checked} positions ({castles} castling moves, {promotions} promotions among the legal moves)")
    print(f"largest prior difference {worst_p:.2f} percentage points, largest value difference {worst_v:.4f}")


if __name__ == "__main__":
    main()
