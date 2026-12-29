"""Positions next to the games of a store, labelled by a teacher, as shards of lines.

    python bench/offline_shard.py OUT TEACHER SHARD [SHARD ...] [--per-game 5] [--nodes 200]

`bench/value_offline.py` found our net's value good on the positions a game
reaches and poor on the ones next to them, which a store of strong games does
not hold. This makes them. From each game it takes `--per-game` plies, and at
each one leaves the game by one move:

    random   a legal move drawn evenly from those the game did not play
    tried    a move the game's search visited and did not play, drawn by its
             share of the visits (the stored policy target); random if there
             is none

The position after that move is the training position. Its value and policy
targets come from the teacher, which is one of two things:

    NET.onnx     an Lc0 network read by `chessbot.lc0_net`: its win/draw/loss
                 output, and its policy over the legal moves
    a checkpoint one of our nets with a search on top: a PUCT search of
                 `--nodes` nodes from the position (8 leaves a call, no noise).
                 The policy target is each move's share of the visits. The
                 value target has the search's root value as win less loss, and
                 the net's own draw share where that leaves room for it

A position where the game is over is skipped.

Two options make the controls of that. `--stay` takes the game's own move at
the same plies of the same games, so the positions are on the game line and
only the labels are the teacher's. `--own CHECKPOINT --own-head policy|value`
takes that one head's targets from our net's bare output instead (no search),
which leaves the head close to where it was and lets the teacher train the
other alone.

The output is a folder of line shards (`gamestore.write_lines`): the game's
moves up to the ply, then the move off it, so a replay gives the position its
real history. `kind.npy` in each part says how each line left the game (0
random, 1 tried, 2 stayed on it). Train on them with `train_supervised --extra OUT`.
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
from chessbot.net import net_from_checkpoint, wdl_to_scalar

RANDOM, TRIED, STAYED = 0, 1, 2


def live(pos) -> bool:
    return pos.outcome() is None and bool(pos.legal_moves())


def branches(shard, g: int, per_game: int, rng: random.Random, first: int = 6, stay: bool = False):
    """(line, position after it, kind) for up to `per_game` plies of game g.

    With `stay` the line follows the game's own move at each of those plies. The
    draws are made all the same, so the plies are the ones the lines off the game
    leave at.
    """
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
            if stay:
                kind, other = STAYED, mine
            after = pos.after(legal[other])
            if live(after):
                yield np.append(played[:i], other).astype(np.uint16), fen, after, kind
        pos = pos.after(legal[mine])


@torch.no_grad()
def label(teacher, positions, device):
    """The teacher's policy over each position's legal moves, and its win/draw/loss."""
    obs = torch.from_numpy(np.stack([np.asarray(p.encode()) for p in positions]).astype(np.float32))
    logits, wdl = teacher(obs.to(device))  # an Lc0 net gives log shares, ours logits: softmax serves both
    logits, wdl = logits.float().cpu(), torch.softmax(wdl.float(), -1).cpu().numpy()
    idx, prob = [], []
    for row, pos in zip(logits, positions):
        legal = torch.tensor([pos.policy_index(m) for m in pos.legal_moves()])
        idx.append(legal.numpy().astype(np.uint16))
        prob.append(torch.softmax(row[legal], 0).numpy().astype(np.float16))
    return idx, prob, wdl / wdl.sum(1, keepdims=True)


@torch.no_grad()
def label_by_search(net, positions, device, nodes: int):
    """Our own search as the teacher: visit shares and the root value."""
    search = core.ChessSearch(positions, sims=nodes, root_noise=False, leaves=8, puct=True)
    while (obs := search.next_batch()) is not None:
        logits, wdl = net(torch.from_numpy(np.asarray(obs)).to(device))
        search.submit(np.ascontiguousarray(logits.float().cpu().numpy()),
                      np.ascontiguousarray(wdl_to_scalar(wdl.float()).cpu().numpy().astype(np.float32)))
    q = np.clip(np.asarray(search.values(), np.float32), -1, 1)
    obs = torch.from_numpy(np.stack([np.asarray(p.encode()) for p in positions]).astype(np.float32))
    draw = torch.softmax(net(obs.to(device))[1].float(), -1)[:, 1].cpu().numpy()
    draw = np.minimum(draw, 1 - np.abs(q))
    wdl = np.stack([(1 - draw + q) / 2, draw, (1 - draw - q) / 2], axis=1)
    idx, prob = [], []
    for pos, rows in zip(positions, search.root_visits()):
        total = max(1, sum(count for _, count in rows))
        idx.append(np.array([pos.policy_index(uci) for uci, _ in rows], np.uint16))
        prob.append(np.array([count / total for _, count in rows], np.float16))
    return idx, prob, wdl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("teacher")
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--per-game", type=int, default=5)
    ap.add_argument("--games", type=int, default=None, help="games taken from each shard (default all)")
    ap.add_argument("--part", type=int, default=200_000, help="lines in each shard written")
    ap.add_argument("--nodes", type=int, default=200, help="nodes of the search, with a checkpoint as teacher")
    ap.add_argument("--batch", type=int, default=None,
                    help="positions labelled together (1024 for a network, 512 searches at once)")
    ap.add_argument("--stay", action="store_true",
                    help="the game's own move at each ply: the same plies, on the game line")
    ap.add_argument("--own", default=None, help="one of our checkpoints, for --own-head")
    ap.add_argument("--own-head", choices=["policy", "value"], default=None,
                    help="take this head's targets from --own's bare output, not from the teacher")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if bool(a.own) != bool(a.own_head):
        ap.error("--own and --own-head go together")

    rng = random.Random(a.seed)
    device = a.device or ("mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"))
    if a.teacher.endswith(".onnx"):
        teacher = Lc0Module(a.teacher).to(device).eval()
        teach = lambda positions: label(teacher, positions, device)
        said = a.teacher
    else:
        teacher, _ = net_from_checkpoint(a.teacher, core.OBS_PLANES, (8, 8), core.POLICY_LEN, device)
        teacher.eval()
        teach = lambda positions: label_by_search(teacher, positions, device, a.nodes)
        said = f"{a.teacher} with a search of {a.nodes} nodes"
    if a.own:
        own, _ = net_from_checkpoint(a.own, core.OBS_PLANES, (8, 8), core.POLICY_LEN, device)
        own.eval()
        whole = teach

        def teach(positions):
            idx, prob, wdl = whole(positions)
            ours = label(own, positions, device)
            return (ours[0], ours[1], wdl) if a.own_head == "policy" else (idx, prob, ours[2])

        said += f", the {a.own_head} from {a.own}"
    if a.stay:
        said += ", on the game line"
    a.batch = a.batch or (1024 if a.teacher.endswith(".onnx") else 512)
    os.makedirs(a.out, exist_ok=True)

    part = {"fens": [], "lines": [], "idx": [], "p": [], "wdl": [], "kind": []}
    wait: list = []
    written = lines = 0
    t0 = time.time()

    def flush_wait():
        if not wait:
            return
        idx, prob, wdl = teach([w[2] for w in wait])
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
        print(f"{path}: {len(part['lines']):,} lines, {100 * np.mean(np.array(part['kind']) == TRIED):.0f} % tried, "
              f"mean |value| {np.abs(v[:, 0] - v[:, 2]).mean():.2f}; {lines:,} in all, "
              f"{lines / (time.time() - t0):.0f} a second", flush=True)
        for value in part.values():
            value.clear()

    for shard in gamestore.open_shards(a.shards):
        games = list(range(shard.games))
        if a.games is not None:
            games = rng.sample(games, min(a.games, len(games)))
        for g in games:
            for item in branches(shard, g, a.per_game, rng, stay=a.stay):
                wait.append(item)
                if len(wait) == a.batch:
                    flush_wait()
                    if len(part["lines"]) >= a.part:
                        flush_part()
    flush_wait()
    flush_part()
    print(f"done: {lines:,} lines in {written} shards under {a.out}, teacher {said}", flush=True)


if __name__ == "__main__":
    main()
