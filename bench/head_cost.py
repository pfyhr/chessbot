"""How much of a training step is the flat policy head, and what would Lc0's 1858-move head save?

Our policy has 4672 outputs (AlphaZero's 73 planes x 64 squares); about 60 % of them are moves
that can never be legal (e.g. a queen move off the board's edge), so their rows in `policy_fc`
never see a real target. Lc0's 1858 outputs are exactly the geometrically possible moves. This
times one supervised step (forward, sparse policy + WDL loss, backward, AdamW) on synthetic
batches for three policy lengths: 4672 (ours), 1858 (Lc0's), and 8 (stand-in for "no head", to
isolate the head's share). Timing only: no move mapping, no data.

    python bench/head_cost.py --device mps --sizes 6x96,10x128,15x192 --batches 1024,4096
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

from chessbot.net import Net

PLANES = 119  # overwritten from the core when it is importable
try:
    import chessbot_core as core

    PLANES = core.OBS_PLANES
except Exception:
    pass


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def step_ms(device, blocks, channels, policy_len, batch, bottleneck, steps, warm, legal=40):
    torch.manual_seed(0)
    net = Net(PLANES, (8, 8), policy_len, blocks, channels, policy_bottleneck=bottleneck).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    x = (torch.rand(batch, PLANES, 8, 8, device=device) < 0.1).float()
    idx = torch.randint(0, policy_len, (batch, min(legal, policy_len)), device=device)
    p = torch.softmax(torch.randn(idx.shape, device=device), dim=1)
    wdl = torch.softmax(torch.randn(batch, 3, device=device), dim=1)
    for i in range(warm + steps):
        if i == warm:
            sync(device)
            t0 = time.perf_counter()
        logits, wl = net(x)
        pl = -(p * F.log_softmax(logits.float(), -1).gather(1, idx)).sum(1).mean()
        vl = -(wdl * F.log_softmax(wl.float(), -1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        (pl + vl).backward()
        opt.step()
    sync(device)
    ms = (time.perf_counter() - t0) / steps * 1e3
    params = sum(t.numel() for t in net.parameters())
    head = sum(t.numel() for t in net.policy_fc.parameters())
    return ms, params, head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda")
    ap.add_argument("--sizes", default="6x96,10x128,15x192")
    ap.add_argument("--batches", default="1024,4096")
    ap.add_argument("--bottleneck", type=int, default=32)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--out", default=None, help="append JSON rows here")
    a = ap.parse_args()
    print(f"device {a.device}, {PLANES} input planes, bottleneck {a.bottleneck}, torch {torch.__version__}")
    print(f"{'net':>7} {'batch':>5} | {'4672 ms':>8} {'1858 ms':>8} {'nohead ms':>9} | "
          f"{'head share':>10} {'1858 saves':>10} | {'head/params 4672':>17}")
    for size in a.sizes.split(","):
        blocks, channels = map(int, size.split("x"))
        for batch in map(int, a.batches.split(",")):
            r = {L: step_ms(a.device, blocks, channels, L, batch, a.bottleneck, a.steps, a.warm)
                 for L in (4672, 1858, 8)}
            t46, t18, t0 = r[4672][0], r[1858][0], r[8][0]
            row = dict(device=a.device, net=size, batch=batch, bottleneck=a.bottleneck,
                       ms_4672=t46, ms_1858=t18, ms_nohead=t0,
                       head_share=(t46 - t0) / t46, saving_1858=(t46 - t18) / t46,
                       params_4672=r[4672][1], head_params_4672=r[4672][2], params_1858=r[1858][1])
            print(f"{size:>7} {batch:>5} | {t46:8.1f} {t18:8.1f} {t0:9.1f} | "
                  f"{row['head_share']:10.0%} {row['saving_1858']:10.0%} | "
                  f"{r[4672][2]/1e6:6.2f}M / {r[4672][1]/1e6:6.2f}M")
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
