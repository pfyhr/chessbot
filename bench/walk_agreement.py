"""How far the level walk's search is from the one-at-a-time walk's.

With `TreeThreads` at 2 or more a network call's leaves are gathered level by
level (`mcts/levels.rs`). That is the same search for every thread count and
another one than the walk that runs one simulation after another: a value
found on the way (a cached position, a mate) is backed up at the end of a
pass, not before the next simulation, and all the visits that run into a leaf
that is waiting stay counted until the call comes back. Whether it plays as
well is a match's question. This is the check to make before one: on the same
positions, with the same network and the same nodes,

- how often the two walks play the same move, and
- how far apart their root visit distributions are (total variation: half
  the sum of the absolute differences of the visit shares).

Two searches by the old walk that differ only in the leaves a call (32 and
64) give the scale: that much difference is known to be harmless at equal
nodes, and wider calls are what the engine already plays with.

Every search of a kind runs with a cache of its own, as an engine's does;
the positions are searched several at a time, so that the network is called
with wide batches whatever the leaves a search.

Usage: python bench/walk_agreement.py --run RUN [--device mps] [--positions 200]
                                      [--nodes 800,6400] [--leaves 32]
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


def search(net, device: str, fens: list[str], nodes: int, leaves: int, **walk) -> list[dict[str, int]]:
    """Root visits by move for every position, searched together."""
    s = cc.ChessSearch([cc.Position.from_fen(f) for f in fens], sims=nodes, seed=7, root_noise=False,
                       leaves=leaves, puct=True, cache=cc.EvalCache(), **walk)
    while True:
        batch = s.next_batch_packed()
        if batch is None:
            if s.resting():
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
        s.submit_packed(compact, values)
    return [dict(rows) for rows in s.root_visits()]


def compare(a: dict[str, int], b: dict[str, int]) -> tuple[bool, float]:
    """Whether two searches play the same move, and the total variation
    between their visit shares."""
    na, nb = max(1, sum(a.values())), max(1, sum(b.values()))
    tv = 0.5 * sum(abs(a.get(m, 0) / na - b.get(m, 0) / nb) for m in set(a) | set(b))
    return max(a, key=a.get) == max(b, key=b.get), tv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--openings", type=Path, default=Path(__file__).parent / "openings-8moves-4000.epd")
    ap.add_argument("--positions", type=int, default=200)
    ap.add_argument("--nodes", default="800,6400")
    ap.add_argument("--leaves", type=int, default=32)
    ap.add_argument("--together", type=int, default=16, help="positions searched in one go")
    ap.add_argument("--threads", type=int, default=2, help="tree threads of the level walk")
    a = ap.parse_args()

    lines = a.openings.read_text().split("\n")
    step = max(1, len(lines) // a.positions)
    fens = [ln.strip() + " 0 1" for ln in lines[::step] if ln.strip()][:a.positions]
    net = Engine(a.run, a.blocks, a.channels, a.device).net()

    for nodes in (int(x) for x in a.nodes.split(",")):
        started = time.perf_counter()
        new, scale = [], []
        for at in range(0, len(fens), a.together):
            some = fens[at:at + a.together]
            old = search(net, a.device, some, nodes, a.leaves)
            level = search(net, a.device, some, nodes, a.leaves, tree_threads=a.threads)
            wide = search(net, a.device, some, nodes, 2 * a.leaves)
            new += [compare(x, y) for x, y in zip(old, level)]
            scale += [compare(x, y) for x, y in zip(old, wide)]
        print(json.dumps(dict(
            nodes=nodes, leaves=a.leaves, positions=len(fens),
            same_move_old_vs_level=round(float(np.mean([s for s, _ in new])), 3),
            tv_old_vs_level=round(float(np.mean([t for _, t in new])), 4),
            same_move_old_vs_old_wider=round(float(np.mean([s for s, _ in scale])), 3),
            tv_old_vs_old_wider=round(float(np.mean([t for _, t in scale])), 4),
            seconds=round(time.perf_counter() - started, 1),
        )), flush=True)


if __name__ == "__main__":
    main()
