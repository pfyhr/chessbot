"""Our net and an Lc0 net on the same held-out positions of the Lc0 store.

    python bench/val_compare.py VAL_SHARD CHECKPOINT LC0_NET.onnx [--batches 32]

Policy: cross-entropy against the search's visit shares, with the softmax taken
over the legal moves only, so that both nets are judged on the same set of
moves, and how often the net's favourite legal move is the search's. Value:
P(win) - P(loss) against the game result and against the search's own value,
as mean squared error and correlation.

The Lc0 net runs through `chessbot.lc0_net.Lc0Module`, which takes our planes.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

import chessbot_core as core
from chessbot import gamestore
from chessbot.lc0_net import Lc0Module
from chessbot.net import net_from_checkpoint, wdl_to_scalar
from chessbot.train_supervised import to_device


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("val")
    ap.add_argument("checkpoint")
    ap.add_argument("lc0_net")
    ap.add_argument("--batches", type=int, default=32, help="of 1024 positions")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    sampler = gamestore.Sampler(gamestore.open_shards([args.val]), capacity=100_000, seed=args.seed)
    batches = [sampler.batch(1024) for _ in range(args.batches)]
    ours, _ = net_from_checkpoint(args.checkpoint, core.OBS_PLANES, (8, 8), core.POLICY_LEN, device)
    nets = {"ours": ours.eval(), "Lc0 net": Lc0Module(args.lc0_net).to(device).eval()}

    print(f"{args.batches * 1024} positions from {args.val}")
    for name, net in nets.items():
        ce = top1 = n = 0.0
        vs, zs, qs = [], [], []
        with torch.no_grad():
            for b in batches:
                x, idx, p, wdl = to_device(b, device, 0.0)
                swdl = to_device(b, device, 1.0)[3]
                logits, w = net(x)
                pad = (p == 0) & (idx == 0)
                legal = logits.float().gather(1, idx).masked_fill(pad, -1e9)
                ce += -(p * torch.log_softmax(legal, dim=1)).sum().item()
                top1 += (legal.argmax(1) == p.argmax(1)).float().sum().item()
                n += len(p)
                vs.append(wdl_to_scalar(w.float()).cpu())
                zs.append((wdl[:, 0] - wdl[:, 2]).cpu())
                qs.append((swdl[:, 0] - swdl[:, 2]).cpu())
        v, z, q = (torch.cat(t).numpy() for t in (vs, zs, qs))
        print(f"{name:8s} policy CE {ce / n:.3f}  top-1 {100 * top1 / n:.1f} %  |  "
              f"value against the result: MSE {np.mean((v - z) ** 2):.3f} r {np.corrcoef(v, z)[0, 1]:.3f}  |  "
              f"against the search's value: MSE {np.mean((v - q) ** 2):.3f} r {np.corrcoef(v, q)[0, 1]:.3f}")
    p = np.concatenate([b["p"] for b in batches]).astype(np.float64)
    p /= np.clip(p.sum(1, keepdims=True), 1e-6, None)
    entropy = -(p * np.log(np.clip(p, 1e-12, None))).sum(1).mean()
    print(f"the target's own entropy {entropy:.3f}; the search's value against the result: "
          f"MSE {np.mean((q - z) ** 2):.3f} r {np.corrcoef(q, z)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
