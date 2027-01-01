"""Score checkpoints on one large, fixed sample of a validation shard.

The trainer reads 8 batches of 1024 positions, which leaves about half a point of top-1
between two nets unresolved. This draws N batches once and scores every net on the same
positions, so differences between nets are paired. `policy` is the cross-entropy with the
softmax over every output, `policy_legal` with the softmax over the legal moves only: a net
trained with --mask-illegal is only comparable on the second.

  python val_large.py --val SHARD_DIR --batches 200 name=path.pt name=path.pt ...
"""
import argparse, json, time
import numpy as np, torch
import chessbot_core as core
from chessbot import gamestore
from chessbot.net import net_from_checkpoint
from chessbot.train_supervised import to_device, sparse_losses

ap = argparse.ArgumentParser()
ap.add_argument("--val", nargs="+", required=True)
ap.add_argument("--batches", type=int, default=200)
ap.add_argument("--device", default="mps")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("nets", nargs="+")
a = ap.parse_args()

val = gamestore.open_shards(a.val)
sampler = gamestore.Sampler(val, capacity=a.batches * 1024, seed=a.seed)
batches = [sampler.batch(1024) for _ in range(a.batches)]
print(f"{a.batches * 1024:,} positions drawn from {sum(s.positions for s in val):,}", flush=True)

res = {}
for spec in a.nets:
    name, path = spec.split("=", 1)
    net, arch = net_from_checkpoint(path, core.OBS_PLANES, (8, 8), core.POLICY_LEN, a.device)
    net.eval(); t0 = time.time()
    top1, pol, polm, valu = [], [], [], []
    with torch.no_grad():
        for b in batches:
            x, idx, p, wdl = to_device(b, a.device, 0.0)
            logits, wl = net(x)
            pl, vl = sparse_losses(logits, wl, idx, p, wdl)
            plm, _ = sparse_losses(logits, wl, idx, p, wdl, mask_illegal=True)
            pad = (p == 0) & (idx == 0)
            ll = logits.float().gather(1, idx).masked_fill(pad, -1e9)
            top1.append((ll.argmax(1) == p.argmax(1)).float().mean().item())
            pol.append(pl.item()); polm.append(plm.item()); valu.append(vl.item())
    res[name] = dict(top1=np.array(top1), policy=np.array(pol), policy_legal=np.array(polm), value=np.array(valu))
    r = res[name]
    print(json.dumps(dict(net=name, blocks=arch["blocks"], channels=arch["channels"],
                          top1=round(100 * r["top1"].mean(), 3), top1_se=round(100 * r["top1"].std(ddof=1) / len(top1) ** 0.5, 3),
                          policy=round(r["policy"].mean(), 4), policy_legal=round(r["policy_legal"].mean(), 4),
                          value=round(r["value"].mean(), 4),
                          seconds=round(time.time() - t0))), flush=True)

names = list(res)
for i, x in enumerate(names):
    for y in names[i + 1:]:
        out = dict(pair=f"{y} minus {x}")
        for k, s in (("top1", 100), ("policy", 1), ("policy_legal", 1), ("value", 1)):
            d = s * (res[y][k] - res[x][k])
            out[k] = round(float(d.mean()), 4); out[k + "_se"] = round(float(d.std(ddof=1) / len(d) ** 0.5), 4)
        print(json.dumps(out), flush=True)
