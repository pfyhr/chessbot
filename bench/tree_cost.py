"""What the tree costs per node, with the network's time left out.

On a card the engine drives the search through the packed bridge
(`next_batch_packed`, `submit_packed`), and what is not the network call is
this: selection, move generation, packing the positions, expansion, the
backup, and the cache. The network's speed does not enter, so the number can
be measured on any machine: here the net runs wherever it runs and only the
two bridge calls are timed.

It is the core's share. The engine adds a little Python around every call
(`bench/search_profile.py` on a card reports the two together).

`--threads` takes the walks to time, by tree threads: `1` is the walk that
runs one simulation after another, `2` and up the level walk on that many
threads (the `TreeThreads` option), and `L1` the level walk on the calling
thread alone, which is what its thread counts are fairly compared with. The
level walk is another search than the first, so its trees differ a little in
shape; between its own thread counts they are the same tree.

The tree threads help only while they are awake when a call comes back, and
they sleep 3 ms after the last work (`set_tree_awake_ms`). On a fast card the
call is shorter than that. Where it is not, as on a Mac, `--awake-ms` keeps
them awake through it, which is what a fast card would do: the number then
says what the threads are worth, not what this machine's network lets them
be.

Usage: python bench/tree_cost.py --run RUN [--device mps] [--nodes 25600]
                                 [--threads 1,L1,2,4] [--awake-ms 200]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import chessbot_core as cc
from chessbot.net import wdl_to_scalar
from chessbot.pipeline import unpack_obs
from chessbot.uci import Engine, default_device

from search_profile import POSITIONS


def walk(spec: str) -> dict:
    """`ChessSearch` arguments for one entry of `--threads`."""
    if spec.upper().startswith("L"):
        return dict(tree_threads=int(spec[1:]), level_walk=True)
    return dict(tree_threads=int(spec))


def run(net, device: str, fen: str, nodes: int, leaves: int, cache,
        threads: str = "1") -> tuple[float, int, int]:
    """Seconds inside the core, nodes, network calls."""
    search = cc.ChessSearch(
        [cc.Position.from_fen(fen)], sims=nodes, seed=7, root_noise=False, leaves=leaves,
        puct=True, cache=cache, **walk(threads),
    )
    inside, calls = 0.0, 0
    while True:
        t0 = time.perf_counter()
        batch = search.next_batch_packed()
        inside += time.perf_counter() - t0
        if batch is None:
            if search.resting():
                continue
            break
        bits, scale, legal = batch
        with torch.no_grad():
            planes = unpack_obs(torch.from_numpy(bits.view(np.int64)).to(device),
                                torch.from_numpy(scale).to(device), cc.OBS_SHAPE)
            logits, wdl = net(planes)
            compact = logits.gather(1, torch.from_numpy(legal).to(device).long())
            compact = np.ascontiguousarray(compact.float().cpu().numpy())
            values = wdl_to_scalar(wdl.float()).cpu().numpy().astype(np.float32)
        t0 = time.perf_counter()
        search.submit_packed(compact, values)
        inside += time.perf_counter() - t0
        calls += 1
    return inside, int(search.nodes()[0]), calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--nodes", type=int, default=25600)
    ap.add_argument("--leaves", default="32,128")
    ap.add_argument("--cache", type=int, default=1_000_000, help="0 for none")
    ap.add_argument("--repeat", type=int, default=1,
                    help="search every position this many times; the least time counts")
    ap.add_argument("--threads", default="1",
                    help="walks to time, e.g. 1,L1,2,4: tree threads, L1 the level walk alone")
    ap.add_argument("--positions", type=int, default=len(POSITIONS),
                    help="search only the first so many of the positions")
    ap.add_argument("--awake-ms", type=float, default=None,
                    help="keep the tree threads awake this long after a call (3 ms unless set)")
    a = ap.parse_args()
    if a.awake_ms is not None:
        cc.set_tree_awake_ms(a.awake_ms)

    engine = Engine(a.run, a.blocks, a.channels, a.device)
    net = engine.net()
    for leaves in (int(x) for x in a.leaves.split(",")):
        for threads in a.threads.split(","):
            total, nodes, calls = 0.0, 0, 0
            for fen in POSITIONS[:a.positions]:
                best = None
                for _ in range(a.repeat):
                    cache = cc.EvalCache(a.cache) if a.cache else None
                    got = run(net, a.device, fen, a.nodes, leaves, cache, threads)
                    if best is None or got[0] < best[0]:
                        best = got
                total, nodes, calls = total + best[0], nodes + best[1], calls + best[2]
            print(json.dumps(dict(leaves=leaves, threads=threads, awake_ms=a.awake_ms,
                                  cache=a.cache, nodes=nodes, calls=calls,
                                  core_us_per_node=round(1e6 * total / nodes, 3))),
                  flush=True)


if __name__ == "__main__":
    main()
