"""Where a search's time goes on this machine: the network call or the tree.

Runs the UCI engine's own search (`Engine.run_search`, what a game uses) from
a few positions at a fixed node count, for each search rule and each call
width asked for, and reports nodes per second, positions per network call and
the share of the time spent inside the network call. What is left is the
tree: selection, move generation, encoding the positions, the backup.

The last rows are the network alone at fixed batch sizes through the same
call, which is the most positions per second the engine could be fed.

`--phases` splits what is not the network call: `gather` is the core picking
and encoding the next batch, `apply` is the core taking the results in, and
`other` is the engine's own loop around them (the clock, the poll, Python).
All three are microseconds of the searching thread per node. With `--overlap`
the network column is the time that thread spent sending a batch and waiting
for one, not the card's time.

`--inference eager` forces the plain PyTorch call on a CUDA card, where the
default is the graphed one (`chessbot.play_forward`).

Usage: python bench/search_profile.py --run RUN [--device cuda] [--inference eager]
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


REAL_SEARCH = cc.ChessSearch


class TimedSearch:
    """The core's search, with the time inside its two calls of a search added up."""

    spent = {"gather": 0.0, "apply": 0.0}

    def __init__(self, *args, **kwargs):
        self._search = REAL_SEARCH(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._search, name)

    def _timed(self, key, call, *args):
        t0 = time.perf_counter()
        out = call(*args)
        TimedSearch.spent[key] += time.perf_counter() - t0
        return out

    def next_batch(self):
        return self._timed("gather", self._search.next_batch)

    def next_batch_packed(self):
        return self._timed("gather", self._search.next_batch_packed)

    def submit(self, *args):
        return self._timed("apply", self._search.submit, *args)

    def submit_packed(self, *args):
        return self._timed("apply", self._search.submit_packed, *args)


def profile(engine: Engine, search: str, leaves: int, nodes: int) -> dict:
    engine.search, engine.leaves = search, leaves
    engine.pos = cc.Position()
    engine.run_search(max(64, nodes // 8))  # the call sizes this width uses, once
    # Each line starts with nothing kept: the lines before it searched the
    # same positions, and would hand this one most of its answers.
    if (kept := engine.eval_cache()) is not None:
        kept.clear()
    total = done = net = 0.0
    calls = rows = cached = 0
    TimedSearch.spent.update(gather=0.0, apply=0.0)
    for fen in POSITIONS:
        engine.pos = cc.Position.from_fen(fen)
        _, _, elapsed, _, n = engine.run_search(nodes)
        total += elapsed
        done += n
        net += engine.last["net"]
        calls += engine.last["batches"]
        rows += engine.last["rows"]
        cached += engine.last["cached"]
    out = dict(
        search=search, leaves=leaves, nodes_per_s=round(done / total),
        per_call=round(rows / max(calls, 1), 1),
        ms_per_call=round(1e3 * net / max(calls, 1), 3),
        from_cache=round(cached / max(done, 1), 3),
        net_share=round(net / total, 3),
        tree_us_per_node=round(1e6 * (total - net) / done, 1),
    )
    if cc.ChessSearch is TimedSearch:
        gather, apply = TimedSearch.spent["gather"], TimedSearch.spent["apply"]
        out.update(
            net_us_per_node=round(1e6 * net / done, 2),
            gather_us_per_node=round(1e6 * gather / done, 2),
            apply_us_per_node=round(1e6 * apply / done, 2),
            other_us_per_node=round(1e6 * (total - net - gather - apply) / done, 2),
        )
    return out


def network_alone(engine: Engine, batch: int, seconds: float = 3.0) -> dict:
    """Positions per second through the engine's own network call, nothing else."""
    planes, h, w = cc.OBS_SHAPE
    fwd = engine.forward()
    if fwd is None:
        obs = np.zeros((batch, planes, h, w), np.float32)
        call = lambda: engine.evaluate(obs)
    else:
        packed = (np.zeros((batch, planes), np.uint64), np.zeros((batch, planes), np.float32),
                  np.zeros((batch, 35), np.int32))
        call = lambda: fwd(*packed)
    for _ in range(3):
        call()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        call()
        n += batch
    took = time.perf_counter() - t0
    return dict(network_alone=batch, pos_per_s=round(n / took),
                ms_per_call=round(1e3 * took * batch / n, 3))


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
    ap.add_argument("--inference", default="auto",
                    choices=["auto", "eager", "graphs", "tensorrt"])
    ap.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--overlap", action="store_true",
                    help="walk the tree for the next call while the card works on this one")
    ap.add_argument("--compile", action="store_true", help="torch.compile the graphed network")
    ap.add_argument("--cache", type=int, default=0,
                    help="positions the evaluation cache holds (NNCacheSize); it is emptied "
                         "before each line. 0, the default, times the network path alone")
    ap.add_argument("--tree-threads", type=int, default=1, help="TreeThreads of the engine")
    ap.add_argument("--collisions", type=int, default=25, help="Collisions of the engine, percent")
    ap.add_argument("--phases", action="store_true",
                    help="split the time outside the network call into gather, apply and other")
    a = ap.parse_args()
    if a.phases:
        cc.ChessSearch = TimedSearch

    engine = Engine(a.run, a.blocks, a.channels, a.device, lc0_net=a.lc0_net)
    engine.root_noise = False
    engine.inference, engine.precision, engine.overlap = a.inference, a.precision, a.overlap
    engine.compile = a.compile
    engine.cache_size = a.cache
    engine.tree_threads, engine.collisions = a.tree_threads, a.collisions
    widths = [int(x) for x in a.leaves.split(",")]
    engine.leaves = max(widths)
    planes, h, w = cc.OBS_SHAPE
    path = "eager"
    if engine.forward() is not None:  # captures every graph the widths below need
        path = "tensorrt fp16" if a.inference == "tensorrt" else f"graphs {a.precision}"
    else:
        for b in sorted({padded_size(x) for x in range(1, max(widths) + 1)}):
            engine.evaluate(np.zeros((b, planes, h, w), np.float32))
    print(json.dumps(dict(device=a.device, nodes=a.nodes, positions=len(POSITIONS),
                          inference=path, overlap=a.overlap, compile=a.compile,
                          tree_threads=a.tree_threads, collisions=a.collisions)), flush=True)
    for search in a.searches.split(","):
        for leaves in widths:
            print(json.dumps(profile(engine, search, leaves, a.nodes)), flush=True)
    engine.leaves = max(widths)
    for batch in (1, 8, 32, 128, 256):
        if batch <= padded_size(max(widths)):
            print(json.dumps(network_alone(engine, batch)), flush=True)


if __name__ == "__main__":
    main()
