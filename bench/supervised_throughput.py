"""How fast can supervised training go, and what limits it: the sampler or the GPU?

Two independent ceilings:
  sampler  positions/s one Sampler (one core) can replay and hand out
  gpu      positions/s of the training step alone, on one batch reused
           (unpack + forward + loss + backward + AdamW), per net size,
           batch size, eager/compiled, fp32/bf16

Net sizes are `BLOCKSxCHANNELS` for the residual net we play (`6x96`), or
`tWIDTHxLAYERS` for a transformer over the 64 squares (`t512x15`). The
transformer exists here only to be timed: see `Transformer`.

Usage: python bench/supervised_throughput.py --data DIR [--device cuda]
"""

from __future__ import annotations

import argparse
import gc
import json
import time

import torch
import torch.nn.functional as F
from torch import nn

import chessbot_core as core
from chessbot import gamestore
from chessbot.net import Net
from chessbot.train_chess import pick_device
from chessbot.train_supervised import sparse_losses, to_device


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def bench_sampler(shards, batch, seconds=20.0):
    s = gamestore.Sampler(shards, capacity=200_000, seed=0)
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        s.batch(batch)
        n += batch
    return n / (time.time() - t0)


class Block(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (self.qkv(self.norm1(x))
                   .view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4))
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.norm2(x))


class Transformer(nn.Module):
    """An encoder over the 64 squares, with our inputs and outputs. For timing.

    One token per square (its 119 input planes), a learned vector per square,
    pre-norm blocks with heads of 32 and a feed-forward of 1.5 times the
    width, then 73 move logits from every square (`plane * 64 + square`, the
    core's order) and a WDL head over all squares. Roughly the shape of Lc0's
    transformer nets at the same width and depth, without their smolgen, so
    theirs cost somewhat more per position. Nothing has been trained with it.
    """

    def __init__(self, in_planes: int, policy_len: int, width: int, layers: int):
        super().__init__()
        self.embed = nn.Linear(in_planes, width)
        self.pos = nn.Parameter(torch.zeros(1, 64, width))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.Sequential(
            *[Block(width, max(1, width // 32), width * 3 // 2) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.policy = nn.Linear(width, policy_len // 64)
        self.value = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Flatten(1),
                                   nn.Linear(32 * 64, 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, x):
        t = self.embed(x.flatten(2).transpose(1, 2)) + self.pos
        t = self.norm(self.blocks(t))
        return self.policy(t).transpose(1, 2).flatten(1), self.value(t)


def build(size: str) -> nn.Module:
    if size.startswith("t"):
        width, layers = map(int, size[1:].split("x"))
        return Transformer(core.OBS_PLANES, core.POLICY_LEN, width, layers)
    blocks, channels = map(int, size.split("x"))
    return Net(core.OBS_PLANES, (8, 8), core.POLICY_LEN, blocks, channels)


def bench_gpu(b, device, size, batch, compile_, bf16, steps=60, warm=15, budget=20.0):
    """Positions/s of the training step, peak GiB, and the net's parameters.

    `steps` and `warm` are what a fast net gets. A slow one stops warming up
    after `budget` seconds and is then timed for about `budget` seconds, at
    least 10 steps: a large transformer at 2 s a step would otherwise take
    minutes a row on a box billed by the hour.
    """
    net = build(size).to(device)
    params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    fwd = torch.compile(net) if compile_ else net
    amp = torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=bf16)
    x, idx, p, wdl = to_device(b, device, 0.0)

    def step():
        with amp:
            logits, wl = fwd(x)
        pl, vl = sparse_losses(logits, wl, idx, p, wdl)
        opt.zero_grad(set_to_none=True)
        (pl + vl).backward()
        opt.step()

    step()  # compiles, if it is going to
    sync(device)
    t0 = time.time()
    for i in range(1, warm):
        step()
        if i >= 3:
            sync(device)
            if time.time() - t0 > budget:
                break
    sync(device)
    each = (time.time() - t0) / i
    steps = max(10, min(steps, int(budget / each)))
    t0 = time.time()
    for _ in range(steps):
        step()
    sync(device)
    mem = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else 0.0
    return batch * steps / (time.time() - t0), mem, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sizes", default="6x96,10x128,15x192")
    ap.add_argument("--batches", default="1024,2048,4096")
    ap.add_argument("--modes", default="eager,bf16,compile+bf16")
    ap.add_argument("--skip-sampler", action="store_true")
    a = ap.parse_args()
    device = pick_device(a.device)
    shards = gamestore.open_shards(a.data)

    if not a.skip_sampler:
        rate = bench_sampler(shards, 1024)
        print(json.dumps(dict(kind="sampler", batch=1024, pos_per_s=round(rate))), flush=True)

    big = gamestore.Sampler(shards, capacity=8192, seed=1)
    for size in a.sizes.split(","):
        for batch in map(int, a.batches.split(",")):
            b = big.batch(batch)
            for mode in a.modes.split(","):
                torch.manual_seed(0)
                if device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                row = dict(kind="gpu", net=size, batch=batch, mode=mode)
                try:
                    rate, mem, params = bench_gpu(b, device, size, batch,
                                                  "compile" in mode, "bf16" in mode)
                    row |= dict(pos_per_s=round(rate), peak_gib=round(mem, 2),
                                params_m=round(params / 1e6, 1))
                except RuntimeError as e:
                    # A net this size at this batch does not fit on the card.
                    # That is a result: say so and go on to the next row.
                    if "out of memory" not in str(e).lower():
                        raise
                    row |= dict(oom=True)
                print(json.dumps(row), flush=True)
                torch._dynamo.reset()
                gc.collect()
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
