"""Leaves a call with the real net: fill2.py KIND LEAVES  (16 positions together, 25,600 nodes)"""
import sys, time
from pathlib import Path
import numpy as np, torch
import chessbot_core as cc
from chessbot.net import wdl_to_scalar
from chessbot.pipeline import unpack_obs
from chessbot.uci import Engine
kind, leaves = sys.argv[1], int(sys.argv[2])
lines = (Path.home() / "repos/chessbot-threads/bench/openings-8moves-4000.epd").read_text().split("\n")
fens = [ln.strip() + " 0 1" for ln in lines[::83] if ln.strip()][:16]
net = Engine(Path.home() / "repos/chessbot/runs/mA/A2", 6, 96, "mps").net()
kw = dict(tree_threads=3) if kind == "level" else {}
s = cc.ChessSearch([cc.Position.from_fen(f) for f in fens], sims=25600, seed=7, root_noise=False, leaves=leaves, puct=True, cache=cc.EvalCache(), **kw)
calls = rows = 0; t0 = time.perf_counter()
while True:
    b = s.next_batch_packed()
    if b is None:
        if s.resting(): continue
        break
    bits, scale, legal = b
    with torch.no_grad():
        planes = unpack_obs(torch.from_numpy(bits.view(np.int64)).to("mps"), torch.from_numpy(scale).to("mps"), cc.OBS_SHAPE)
        logits, wdl = net(planes)
        compact = np.ascontiguousarray(logits.gather(1, torch.from_numpy(legal).to("mps").long()).float().cpu().numpy())
        values = wdl_to_scalar(wdl.float()).cpu().numpy().astype(np.float32)
    s.submit_packed(compact, values); calls += 1; rows += legal.shape[0]
print(f"{kind:6s} {leaves:4d} {' '.join(sys.argv[3:]):28s} calls {calls:5d}  leaves a call and position {rows / calls / 16:6.1f}  sent {rows / 16 / 25600:.2f} of nodes  {time.perf_counter() - t0:4.0f} s")
