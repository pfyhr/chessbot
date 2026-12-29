"""What the tree costs per node, with the network's time left out.

On a card the engine drives the search through the packed bridge
(`next_batch_packed`, `submit_packed`), and what is not the network call is
this: selection, move generation, packing the positions, expansion, the
backup, and the cache. The network's speed does not enter, so the number can
be measured on any machine: here the net runs wherever it runs and only the
two bridge calls are timed.

It is the core's share. The engine adds a little Python around every call
(`bench/search_profile.py` on a card reports the two together).

Usage: python bench/tree_cost.py --run RUN [--device mps] [--nodes 25600]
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


def run(net, device: str, fen: str, nodes: int, leaves: int, cache) -> tuple[float, int, int]:
    """Seconds inside the core, nodes, network calls."""
    search = cc.ChessSearch(
        [cc.Position.from_fen(fen)], sims=nodes, seed=7, root_noise=False, leaves=leaves,
        puct=True, cache=cache,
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
    a = ap.parse_args()

    engine = Engine(a.run, a.blocks, a.channels, a.device)
    net = engine.net()
    for leaves in (int(x) for x in a.leaves.split(",")):
        total, nodes, calls = 0.0, 0, 0
        for fen in POSITIONS:
            best = None
            for _ in range(a.repeat):
                cache = cc.EvalCache(a.cache) if a.cache else None
                got = run(net, a.device, fen, a.nodes, leaves, cache)
                if best is None or got[0] < best[0]:
                    best = got
            total, nodes, calls = total + best[0], nodes + best[1], calls + best[2]
        print(json.dumps(dict(leaves=leaves, cache=a.cache, nodes=nodes, calls=calls,
                              core_us_per_node=round(1e6 * total / nodes, 3))), flush=True)


if __name__ == "__main__":
    main()
