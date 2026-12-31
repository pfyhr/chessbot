"""Where one TensorRT network call spends its time, stage by stage.

    python bench/call_split.py --lc0-net NET.pb.gz

`search_profile.py --phases` shows the whole call. This splits it: the copies
into pinned memory, the copies to the card, the unpacking graph, the engine,
the gathering graph, the copy back. Each stage is timed with the card
synchronized after it, so the stages add up to more than a whole call, which
queues them all and waits once. The last lines time two engines of one size
queued on two streams at once: whether the card runs two small calls side by
side or one after the other.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

os.environ["AZ_TRT_ONE_GRAPH"] = "0"  # the stages are separate launches only this way

import chessbot_core as cc  # noqa: E402
from chessbot.uci import Engine  # noqa: E402


def timed(fn, reps: int) -> float:
    """Milliseconds a call, the card idle before and after each."""
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return 1e3 * (time.perf_counter() - t0) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--lc0-net", type=Path, default=None)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sizes", default="32,64,128,256")
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()

    engine = Engine(a.run, a.blocks, a.channels, a.device, lc0_net=a.lc0_net)
    engine.inference = "tensorrt"
    want = [int(x) for x in a.sizes.split(",")]
    engine.leaves = max(want)
    fwd = engine.forward()
    planes = cc.OBS_SHAPE[0]
    sync = torch.cuda.synchronize
    handle = fwd.stream.cuda_stream
    # `keep` is filled largest size first, one entry per size.
    kept = dict(zip(reversed(fwd.sizes), fwd.keep))

    for b in want:
        size = fwd.size_for(b)
        _, ctx, x, first, second, _, before, after = kept[size]
        run, d_bits, d_scale, d_legal, d_out = fwd.graphs[size]
        h_bits, h_scale, h_legal, h_out = fwd.host[0]
        bits = np.zeros((b, planes), np.uint64)
        scale = np.zeros((b, planes), np.float32)
        legal = np.zeros((b, 35), np.int32)

        def to_pinned():
            h_bits[:b].copy_(torch.from_numpy(bits.view(np.int64)))
            h_scale[:b].copy_(torch.from_numpy(scale))
            h_legal[:b, :35].copy_(torch.from_numpy(legal))

        def to_card():
            with fwd.on_stream():
                d_bits[:b].copy_(h_bits[:b], non_blocking=True)
                d_scale[:b].copy_(h_scale[:b], non_blocking=True)
                d_legal[:b].copy_(h_legal[:b], non_blocking=True)
            sync()

        def unpack():
            with fwd.on_stream():
                before.replay()
            sync()

        def core():
            ctx.execute_async_v3(handle)
            sync()

        def gather():
            with fwd.on_stream():
                after.replay()
            sync()

        def back():
            with fwd.on_stream():
                h_out[:b].copy_(d_out[:b], non_blocking=True)
            sync()
            out = h_out[:b].numpy()
            return out[:, :35].copy(), out[:, -1].copy()

        def queued():
            with fwd.on_stream():
                run()
            sync()

        row = dict(positions=b, engine_size=size)
        for name, fn in (("to_pinned", to_pinned), ("to_card", to_card), ("unpack", unpack),
                         ("engine", core), ("gather", gather), ("back", back),
                         ("three_on_card", queued), ("whole", lambda: fwd(bits, scale, legal))):
            row[name + "_ms"] = round(timed(fn, a.reps), 4)
        print(json.dumps(row), flush=True)

    # Two engines of one size on two streams: side by side, or in turn?
    for b in want:
        size = fwd.size_for(b)
        eng, ctx, x, first, second, _, _, _ = kept[size]
        ctx2 = eng.create_execution_context()
        x2, first2, second2 = (torch.zeros_like(t) for t in (x, first, second))
        ctx2.set_input_shape("planes", tuple(x2.shape))
        for name, t in (("planes", x2), ("policy", first2), ("value", second2)):
            ctx2.set_tensor_address(name, t.data_ptr())
        other = torch.cuda.Stream()

        def one():
            ctx.execute_async_v3(handle)
            sync()

        def two():
            ctx.execute_async_v3(handle)
            ctx2.execute_async_v3(other.cuda_stream)
            sync()

        print(json.dumps(dict(engine_size=size, one_ms=round(timed(one, a.reps), 4),
                              two_at_once_ms=round(timed(two, a.reps), 4))), flush=True)


if __name__ == "__main__":
    main()
