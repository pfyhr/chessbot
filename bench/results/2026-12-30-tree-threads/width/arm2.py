"""One arm with or without overlap: root visits, calls and rows.  arm2.py NODES NPOS KIND LEAVES OVERLAP OUT"""
import json, sys, time
from collections import deque
from pathlib import Path
import numpy as np, torch
import chessbot_core as cc
from chessbot.net import wdl_to_scalar
from chessbot.pipeline import unpack_obs
from chessbot.uci import Engine
nodes, npos, kind, leaves, overlap, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
lines = (Path.home() / "repos/chessbot-threads/bench/openings-8moves-4000.epd").read_text().split("\n")
step = max(1, len(lines) // npos)
fens = [ln.strip() + " 0 1" for ln in lines[::step] if ln.strip()][:npos]
net = Engine(Path.home() / "repos/chessbot/runs/mA/A2", 6, 96, "mps").net()
kw = dict(tree_threads=3) if kind == "level" else {}
def evaluate(b):
    bits, scale, legal = b
    with torch.no_grad():
        planes = unpack_obs(torch.from_numpy(bits.view(np.int64)).to("mps"), torch.from_numpy(scale).to("mps"), cc.OBS_SHAPE)
        logits, wdl = net(planes)
        compact = np.ascontiguousarray(logits.gather(1, torch.from_numpy(legal).to("mps").long()).float().cpu().numpy())
        return compact, wdl_to_scalar(wdl.float()).cpu().numpy().astype(np.float32)
t0 = time.perf_counter(); res = []; calls = rows = 0
for at in range(0, len(fens), 16):
    some = fens[at:at + 16]
    s = cc.ChessSearch([cc.Position.from_fen(f) for f in some], sims=nodes, seed=7, root_noise=False, leaves=leaves, puct=True, cache=cc.EvalCache(), **kw)
    out_q = deque()
    while True:
        b = s.next_batch_packed()
        if b is not None:
            out_q.append(evaluate(b)); calls += 1; rows += b[2].shape[0]
        if len(out_q) > overlap or (b is None and out_q):
            s.submit_packed(*out_q.popleft())
        elif b is None:
            if s.resting(): continue
            break
    res += [dict(r) for r in s.root_visits()]
json.dump(dict(visits=res, seconds=time.perf_counter() - t0, fill=rows / calls / 16), open(out, "w"))
