"""How often a move in a shard's games loses search value, and what the positions after it look like."""
import sys, os, numpy as np
for d in sys.argv[1:]:
    off = np.load(f"{d}/game_off.npy"); swdl = np.load(f"{d}/search_wdl.npy", mmap_mode="r"); wdl = np.load(f"{d}/wdl.npy", mmap_mode="r")
    q = swdl[:, 0].astype(np.float32) - swdl[:, 2].astype(np.float32)
    z = wdl[:, 0].astype(np.float32) - wdl[:, 2].astype(np.float32)
    lo, hi = off[:-1].astype(np.int64), off[1:].astype(np.int64)
    last = np.zeros(len(q), bool); last[hi[hi > lo] - 1] = True
    drop = (q[:-1] + q[1:])[~last[:-1]]
    print(f"{os.path.basename(d.rstrip('/'))}: {len(off) - 1} games, {len(q)} positions, {len(q) / max(1, len(off) - 1):.0f} a game; "
          f"moves losing > 0.1: {100 * (drop > 0.1).mean():.1f} %, > 0.2: {100 * (drop > 0.2).mean():.1f} %, > 0.5: {100 * (drop > 0.5).mean():.1f} %; "
          f"mean |search value| {np.abs(q).mean():.2f}; decisive games {100 * (z[lo[hi > lo]] != 0).mean():.0f} %")
