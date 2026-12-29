"""Where a search's time goes on this machine: the network call or the tree.

Runs the UCI engine's own search (`Engine.run_search`, what a game uses) from
a few positions at a fixed node count, for each search rule and each call
width asked for, and reports nodes per second, positions per network call and
the share of the time spent inside the network call. What is left is the
tree: selection, move generation, encoding the positions, the backup.

The last rows are the network alone at fixed batch sizes through the same
call, which is the most positions per second the engine could be fed.

Usage: python bench/search_profile.py --run RUN [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import chessbot_core as cc
from chessbot.uci import Engine, default_device, padded_size

# The start, three middlegames, a queenless middlegame and a rook ending.
POSITIONS = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 4 8",
    "r2q1rk1/1b2bppp/p1np1n2/1p2p3/4P3/1BP2N1P/PP1N1PP1/R1BQR1K1 w - - 2 13",
    "2rq1rk1/pb1nbppp/1p2pn2/3p4/2PP4/1PN1PN2/PB2BPPP/2RQ1RK1 w - - 4 12",
    "r4rk1/pp2ppbp/2n3p1/3p4/3P1B2/2P1PN2/P4PPP/R4RK1 w - - 0 15",
    "8/5pk1/6p1/R6p/7P/6P1/r4PK1/8 w - - 0 40",
)


def profile(engine: Engine, search: str, leaves: int, nodes: int) -> dict:
    engine.search, engine.leaves = search, leaves
    spent = dict(net=0.0, calls=0, rows=0)
    inner = type(engine).evaluate

    def timed(obs):
        t0 = time.perf_counter()
        out = inner(engine, obs)
        spent["net"] += time.perf_counter() - t0
        spent["calls"] += 1
        spent["rows"] += len(obs)
        return out

    engine.evaluate = timed
    try:
        engine.pos = cc.Position()
        engine.run_search(max(64, nodes // 8))  # the call sizes this width uses, once
        spent.update(net=0.0, calls=0, rows=0)
        total = done = 0.0
        for fen in POSITIONS:
            engine.pos = cc.Position.from_fen(fen)
            _, _, elapsed, _, n = engine.run_search(nodes)
            total += elapsed
            done += n
    finally:
        del engine.evaluate
    return dict(
        search=search, leaves=leaves, nodes_per_s=round(done / total),
        per_call=round(spent["rows"] / spent["calls"], 1),
        ms_per_call=round(1e3 * spent["net"] / spent["calls"], 2),
        net_share=round(spent["net"] / total, 3),
        tree_us_per_node=round(1e6 * (total - spent["net"]) / done, 1),
    )


def network_alone(engine: Engine, batch: int, seconds: float = 3.0) -> dict:
    planes, h, w = cc.OBS_SHAPE
    obs = np.zeros((batch, planes, h, w), np.float32)
    for _ in range(3):
        engine.evaluate(obs)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        engine.evaluate(obs)
        n += batch
    return dict(network_alone=batch, pos_per_s=round(n / (time.perf_counter() - t0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--lc0-net", type=Path, default=None)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--nodes", type=int, default=3200)
    ap.add_argument("--searches", default="gumbel,puct")
    ap.add_argument("--leaves", default="8,32,128,256")
    a = ap.parse_args()

    engine = Engine(a.run, a.blocks, a.channels, a.device, lc0_net=a.lc0_net)
    engine.root_noise = False
    widths = [int(x) for x in a.leaves.split(",")]
    planes, h, w = cc.OBS_SHAPE
    for b in sorted({padded_size(x) for x in range(1, max(widths) + 1)}):
        engine.evaluate(np.zeros((b, planes, h, w), np.float32))
    print(json.dumps(dict(device=a.device, nodes=a.nodes, positions=len(POSITIONS))), flush=True)
    for search in a.searches.split(","):
        for leaves in widths:
            print(json.dumps(profile(engine, search, leaves, a.nodes)), flush=True)
    for batch in (1, 32, 128, 256):
        print(json.dumps(network_alone(engine, batch)), flush=True)


if __name__ == "__main__":
    main()
