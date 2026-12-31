"""What keeping the tree between moves saves at a fixed number of nodes.

Plays one game from the opening position, each side an engine of its own as
in a match, so a side's next search comes two moves after its last: its own
move and the reply. Once with `KeepTree` off and once with it on, and for each
prints, per move: the nodes searched, the nodes kept from the last search and
their share of the budget, the positions the network was asked for and those
the cache answered, and the wall time.

`go nodes` counts the nodes kept as searched, as Lc0 does, so with the tree
kept a move runs that many fewer new ones in that much less time. The two
arms play their own games: the kept tree is another search, and plays other
moves.

Usage: python bench/keep_tree.py --run RUN [--device mps] [--nodes 800] [--plies 60]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

from chessbot.uci import Engine, default_device


def game(sides: list[Engine], nodes: int, plies: int) -> dict:
    """Play up to `plies` plies, the sides taking turns, and average what the searches did."""
    moves: list[str] = []
    new = kept = rows = cached = 0
    wall = 0.0
    for ply in range(plies):
        engine = sides[ply % 2]
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            engine.handle("position startpos" + (" moves " + " ".join(moves) if moves else ""))
            t0 = time.perf_counter()
            engine.handle(f"go nodes {nodes}")
            wall += time.perf_counter() - t0
        best = said.getvalue().split()[-1]
        if best == "0000":  # the game is over
            break
        moves.append(best)
        last = engine.last
        new += last["done"] - last["kept"]
        kept += last["kept"]
        rows += last["rows"]
        cached += last["cached"]
    n = max(len(moves), 1)
    return dict(
        keep_tree=sides[0].keep_tree, plies=len(moves),
        new_per_move=round(new / n, 1), kept_per_move=round(kept / n, 1),
        share_kept=round(kept / max(new + kept, 1), 3),
        net_rows_per_move=round(rows / n, 1), from_cache_per_move=round(cached / n, 1),
        ms_per_move=round(1e3 * wall / n, 1),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--nodes", type=int, default=800)
    ap.add_argument("--plies", type=int, default=60)
    ap.add_argument("--leaves", type=int, default=0, help="positions per network call; 0 is the engine's own")
    a = ap.parse_args()

    print(json.dumps(dict(run=str(a.run), device=a.device, nodes=a.nodes, plies=a.plies,
                          leaves=a.leaves)), flush=True)
    # Load the network and pay for the first call of every size once, in an
    # engine that plays no game: its searches fill its own cache, and a side
    # that started with those answers would not be the other arm's equal.
    warm = Engine(a.run, a.blocks, a.channels, a.device)
    warm.leaves = a.leaves
    with contextlib.redirect_stdout(io.StringIO()):
        warm.handle("isready")
    for keep in (False, True):
        sides = []
        for _ in range(2):
            engine = Engine(a.run, a.blocks, a.channels, a.device)
            engine.leaves, engine.keep_tree = a.leaves, keep
            engine.cache = warm.cache  # one copy of the network; a cache and a tree for each side
            sides.append(engine)
        print(json.dumps(game(sides, a.nodes, a.plies)), flush=True)

if __name__ == "__main__":
    main()
