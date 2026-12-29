"""How far the graphed network call is from the eager one, on real positions.

Plays random games for positions, runs them through the eager fp32 net and
through `PlayForward` at each precision, and reports over the legal moves:
the largest logit difference, how often the two agree on the most likely
move, the largest change in any move's probability, and the value difference.
Needs a CUDA card.

Usage: python bench/forward_check.py --run RUN [--positions 2048]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import chessbot_core as cc
from chessbot.net import net_from_checkpoint, wdl_to_scalar
from chessbot.play_forward import PlayForward


def positions(n: int, seed: int = 5):
    rng = np.random.default_rng(seed)
    obs, legal = [], []
    pos, ply = cc.Position(), 0
    while len(obs) < n:
        moves = pos.legal_moves()
        if pos.outcome() is not None or not moves or ply > 120:
            pos, ply = cc.Position(), 0
            continue
        obs.append(pos.encode())
        legal.append([pos.policy_index(m) for m in moves])
        pos, ply = pos.after(moves[rng.integers(len(moves))]), ply + 1
    return np.stack(obs).astype(np.float32), legal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--generation", type=int, default=None)
    ap.add_argument("--positions", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    paths = sorted(a.run.glob("gen*.pt"))
    path = paths[-1] if a.generation is None else a.run / f"gen{a.generation}.pt"
    planes, h, w = cc.OBS_SHAPE
    net, arch = net_from_checkpoint(path, planes, (h, w), cc.POLICY_LEN, "cuda")
    net.eval()
    obs, legal = positions(a.positions)
    print(json.dumps(dict(net=str(path.name), arch=arch, positions=len(obs))), flush=True)

    def probs(rows):
        return [np.exp(r - r.max()) / np.exp(r - r.max()).sum() for r in rows]

    want_l, want_v = [], []
    with torch.no_grad():
        for i in range(0, len(obs), a.batch):
            logits, wdl = net(torch.from_numpy(obs[i:i + a.batch]).to("cuda"))
            logits = logits.float().cpu().numpy()
            want_l += [logits[r, legal[i + r]] for r in range(len(logits))]
            want_v += wdl_to_scalar(wdl.float()).cpu().numpy().tolist()
    want_p = probs(want_l)

    for precision in ("fp32", "fp16", "bf16"):
        fwd = PlayForward(net, "cuda", [a.batch], precision=precision)
        got_l, got_v = [], []
        for i in range(0, len(obs), a.batch):
            rows = legal[i:i + a.batch]
            padded = np.zeros((len(rows), max(map(len, rows))), np.int32)
            for r, row in enumerate(rows):
                padded[r, :len(row)] = row
            compact, values = fwd.dense(obs[i:i + a.batch], padded)
            got_l += [compact[r, :len(row)] for r, row in enumerate(rows)]
            got_v += values.tolist()
        got_p = probs(got_l)
        dv = np.abs(np.array(got_v) - np.array(want_v))
        print(json.dumps(dict(
            precision=precision,
            max_logit_diff=round(float(max(np.abs(g - w_).max() for g, w_ in zip(got_l, want_l))), 4),
            max_prob_diff=round(float(max(np.abs(g - w_).max() for g, w_ in zip(got_p, want_p))), 4),
            same_top_move=round(float(np.mean([g.argmax() == w_.argmax()
                                               for g, w_ in zip(got_l, want_l)])), 4),
            max_value_diff=round(float(dv.max()), 4),
            mean_value_diff=round(float(dv.mean()), 5),
        )), flush=True)


if __name__ == "__main__":
    main()
