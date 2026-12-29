"""Positions next to the games of a store, labelled by a teacher, as shards of lines.

    python bench/offline_shard.py OUT TEACHER.onnx SHARD [SHARD ...] [--per-game 5]

`bench/value_offline.py` found our net's value good on the positions a game
reaches and poor on the ones next to them, which a store of strong games does
not hold. This makes them. From each game it takes `--per-game` plies, and at
each one leaves the game by one move:

    random   a legal move drawn evenly from those the game did not play
    tried    a move the game's search visited and did not play, drawn by its
             share of the visits (the stored policy target); random if there
             is none

The position after that move is the training position. Its value and policy
targets come from the teacher, an Lc0 network read by `chessbot.lc0_net`: its
win/draw/loss output, and its policy over the legal moves. A position where the
game is over is skipped.

The output is a folder of line shards (`gamestore.write_lines`): the game's
moves up to the ply, then the move off it, so a replay gives the position its
real history. `kind.npy` in each part says how each line left the game (0
random, 1 tried). Train on them with `train_supervised --extra OUT`.
"""

from __future__ import annotations

import argparse
import os
import random
import time

import numpy as np
import torch

import chessbot_core as core
from chessbot import gamestore
from chessbot.lc0_net import Lc0Module

RANDOM, TRIED = 0, 1


def live(pos) -> bool:
    return pos.outcome() is None and bool(pos.legal_moves())


def branches(shard, g: int, per_game: int, rng: random.Random, first: int = 6):
    """(line, position after it, kind) for up to `per_game` plies of game g."""
    fen, played, lo, _ = shard.game(g)
    if len(played) < first + 2:
        return
    plies = set(rng.sample(range(first, len(played)), min(per_game, len(played) - first)))
    pos = core.Position.from_fen(fen) if fen else core.Position()
    for i, mine in enumerate(int(m) for m in played):
        legal = {pos.policy_index(m): m for m in pos.legal_moves()}
        if mine not in legal:
            return  # the store and the core disagree on this game: leave it
        if i in plies and len(legal) > 1:
            kind, other = RANDOM, None
            if rng.random() < 0.5:
                a, b = int(shard.pol_off[lo + i]), int(shard.pol_off[lo + i + 1])
                idx = np.asarray(shard.pol_idx[a:b]).astype(np.int64)
                p = np.asarray(shard.pol_p[a:b]).astype(np.float64)
                p[idx == mine] = 0
                keep = (p > 0) & np.isin(idx, list(legal))
                if keep.any():
                    kind = TRIED
                    other = int(rng.choices(idx[keep].tolist(), weights=p[keep].tolist())[0])
            if other is None:
                other = rng.choice([k for k in legal if k != mine])
            after = pos.after(legal[other])
            if live(after):
                yield np.append(played[:i], other).astype(np.uint16), fen, after, kind
        pos = pos.after(legal[mine])


@torch.no_grad()
def label(teacher, positions, device):
    """The teacher's policy over each position's legal moves, and its win/draw/loss."""
    obs = torch.from_numpy(np.stack([np.asarray(p.encode()) for p in positions]).astype(np.float32))
    logits, wdl = teacher(obs.to(device))
    logits, wdl = logits.float().cpu(), wdl.float().exp().cpu().numpy()
    idx, prob = [], []
    for row, pos in zip(logits, positions):
        legal = torch.tensor([pos.policy_index(m) for m in pos.legal_moves()])
        idx.append(legal.numpy().astype(np.uint16))
        prob.append(torch.softmax(row[legal], 0).numpy().astype(np.float16))
    return idx, prob, wdl / wdl.sum(1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("teacher")
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--per-game", type=int, default=5)
    ap.add_argument("--games", type=int, default=None, help="games taken from each shard (default all)")
    ap.add_argument("--part", type=int, default=200_000, help="lines in each shard written")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    device = a.device or ("mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"))
    teacher = Lc0Module(a.teacher).to(device).eval()
    os.makedirs(a.out, exist_ok=True)

    part = {"fens": [], "lines": [], "idx": [], "p": [], "wdl": [], "kind": []}
    wait: list = []
    written = lines = 0
    t0 = time.time()

    def flush_wait():
        if not wait:
            return
        idx, prob, wdl = label(teacher, [w[2] for w in wait], device)
        for (line, fen, _, kind), i, p, w in zip(wait, idx, prob, wdl):
            for key, value in zip(part, (fen, line, i, p, w, kind)):
                part[key].append(value)
        wait.clear()

    def flush_part():
        nonlocal written, lines
        if not part["lines"]:
            return
        path = os.path.join(a.out, f"part-{written:03d}")
        gamestore.write_lines(path, part["fens"], part["lines"], part["idx"], part["p"], np.stack(part["wdl"]))
        np.save(os.path.join(path, "kind.npy"), np.array(part["kind"], np.uint8))
        lines += len(part["lines"])
        written += 1
        v = np.stack(part["wdl"])
        print(f"{path}: {len(part['lines']):,} lines, {100 * np.mean(part['kind']):.0f} % tried, "
              f"mean |value| {np.abs(v[:, 0] - v[:, 2]).mean():.2f}; {lines:,} in all, "
              f"{lines / (time.time() - t0):.0f} a second", flush=True)
        for value in part.values():
            value.clear()

    for shard in gamestore.open_shards(a.shards):
        games = list(range(shard.games))
        if a.games is not None:
            games = rng.sample(games, min(a.games, len(games)))
        for g in games:
            for item in branches(shard, g, a.per_game, rng):
                wait.append(item)
                if len(wait) == a.batch:
                    flush_wait()
                    if len(part["lines"]) >= a.part:
                        flush_part()
    flush_wait()
    flush_part()
    print(f"done: {lines:,} lines in {written} shards under {a.out}, teacher {a.teacher}", flush=True)


if __name__ == "__main__":
    main()
