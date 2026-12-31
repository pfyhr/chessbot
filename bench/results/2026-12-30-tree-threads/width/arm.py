"""One arm: root visits of a search setting on the positions, saved as JSON.  arm.py NODES NPOS KIND LEAVES OUT"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path.home() / "repos/chessbot-threads/bench"))
from walk_agreement import search
from chessbot.uci import Engine
nodes, npos, kind, leaves, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
lines = (Path.home() / "repos/chessbot-threads/bench/openings-8moves-4000.epd").read_text().split("\n")
step = max(1, len(lines) // npos)
fens = [ln.strip() + " 0 1" for ln in lines[::step] if ln.strip()][:npos]
net = Engine(Path.home() / "repos/chessbot/runs/mA/A2", 6, 96, "mps").net()
kw = dict(tree_threads=3) if kind == "level" else {}
t0 = time.perf_counter(); res = []
for at in range(0, len(fens), 16):
    res += search(net, "mps", fens[at:at + 16], nodes, leaves, **kw)
json.dump(dict(visits=res, seconds=time.perf_counter() - t0), open(out, "w"))
