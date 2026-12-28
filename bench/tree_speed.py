"""How fast is this machine's CPU at our tree search, with no network at all?

A rented box is a card and whatever CPU its owner put under it, and the CPU
feeds the card: it walks the trees, generates the moves and encodes every
position the network is shown. This runs the self-play driver and one large
search against a fake network (every move equally likely, every position
level) on one thread, and reports evaluations per second. It takes under a
minute, so `rent_bench.sh` runs it before anything else and turns a slow box
away.

  selfplay  256 games at once, 32 simulations a move, the packed bridge:
            many small trees, as in training
  search    one position, 3200 simulations, one leaf a call: one large tree,
            as in play

The fake network makes the trees wider than a real one would. The numbers
compare machines; they are not what a real run costs.

Usage: python bench/tree_speed.py [--seconds 15]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time

import numpy as np

import chessbot_core as core


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return platform.processor()


def selfplay(seconds: float) -> float:
    sp = core.ChessSelfPlay(256, 1_000_000, sims=32, max_considered=32, seed=0)
    values = np.zeros(256, np.float32)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        batch = sp.next_batch_packed()
        if batch is None:
            break
        legal = batch[2]
        sp.submit_packed(np.zeros(legal.shape, np.float32), values[: len(legal)])
        n += len(legal)
    return n / (time.perf_counter() - t0)


def search(seconds: float, sims: int = 3200) -> float:
    logits = np.zeros((1, core.POLICY_LEN), np.float32)
    value = np.zeros(1, np.float32)
    n, seed, t0 = 0, 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        s = core.ChessSearch([core.Position()], sims=sims, max_considered=32, seed=seed)
        while s.next_batch() is not None:
            s.submit(logits, value)
            n += 1
        seed += 1
    return n / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=15.0, help="for each of the two tests")
    a = ap.parse_args()
    print(json.dumps(dict(
        cpu=cpu_name(), threads=os.cpu_count(),
        selfplay_evals_per_s=round(selfplay(a.seconds)),
        search_evals_per_s=round(search(a.seconds)),
    )), flush=True)


if __name__ == "__main__":
    main()
