"""The play engine's network call on a CUDA card.

Eager PyTorch charges a call a price the positions in it barely change: on a
rented 5090 the 6x96 net took 1.1 ms for one position and 2.0 ms for 256
(`bench/results/2026-12-28-gap-to-lc0`). A search that should keep its calls
narrow, because wide ones cost strength at equal nodes, pays that price in
full.

This is the self-play fast path (`pipeline.GraphForward`) shaped for one tree:

- BatchNorm folded into the convolution before it;
- half precision and channels-last, the layout the card's convolutions want;
- one CUDA graph per batch size, captured before the first move, so a call
  is one replay and not a launch per layer from Python;
- bit-packed planes going up and only the legal moves' logits coming down
  (`ChessSearch.next_batch_packed`), through pinned buffers, with one wait
  per call.

The legal-move gather sits inside the graph. A graph needs fixed shapes, so
every row is gathered `WIDTH` wide and the caller reads the columns it asked
for; the columns past a batch's own width hold indices left from earlier
calls, which are valid and ignored.
"""

from __future__ import annotations

import bisect
import contextlib
import copy

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

import chessbot_core as cc
from chessbot.net import ResBlock, wdl_to_scalar
from chessbot.pipeline import unpack_obs

# No chess position has more than 218 legal moves.
WIDTH = 224

PRECISIONS = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def fold_batchnorm(net: nn.Module) -> nn.Module:
    """A copy of `net`, in eval mode, with each BatchNorm folded into the
    convolution it follows.

    In eval mode a BatchNorm is a fixed scale and shift per channel, which a
    convolution's weights and bias can carry. The copy computes the same
    function with one layer fewer per convolution.
    """
    net = copy.deepcopy(net).eval()
    for m in list(net.modules()):
        if isinstance(m, ResBlock):
            m.c1, m.b1 = fuse_conv_bn_eval(m.c1, m.b1), nn.Identity()
            m.c2, m.b2 = fuse_conv_bn_eval(m.c2, m.b2), nn.Identity()
        elif isinstance(m, nn.Sequential):
            for i in range(len(m) - 1):
                if isinstance(m[i], nn.Conv2d) and isinstance(m[i + 1], nn.BatchNorm2d):
                    m[i], m[i + 1] = fuse_conv_bn_eval(m[i], m[i + 1]), nn.Identity()
    left = [type(m).__name__ for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    if left:
        raise ValueError(f"{len(left)} BatchNorm layers have no convolution to fold into")
    return net


class PlayForward:
    """Packed batches in, legal logits and values out, as CUDA graphs.

    `sizes` are the batch sizes a graph is captured for; a call is padded up
    to the next one. Call it with what `ChessSearch.next_batch_packed`
    returns and hand the result to `submit_packed`.
    """

    def __init__(self, net: nn.Module, device: str, sizes, precision: str = "fp16",
                 channels_last: bool = True, fold: bool = True):
        if not device.startswith("cuda"):
            raise ValueError(f"CUDA graphs need a CUDA device, not {device!r}")
        c, h, w = cc.OBS_SHAPE
        amp = PRECISIONS[precision]
        net = fold_batchnorm(net) if fold else copy.deepcopy(net).eval()
        if channels_last:
            net = net.to(memory_format=torch.channels_last)
        self.device, self.precision = device, precision
        # A graph records the addresses of the weights it was captured with,
        # not a reference to them: this copy has to live as long as the graphs
        # do. Without it the first allocation after the capture may reuse the
        # weights' memory, and an eager call that lets cuDNN time its
        # algorithms frees it.
        self.net = net
        self.sizes = sorted(set(sizes))
        self.cap = cap = self.sizes[-1]
        # Fixed shapes from here on, so let cuDNN time its algorithms once.
        torch.backends.cudnn.benchmark = True

        def body(bits, scale, legal):
            x = unpack_obs(bits, scale, cc.OBS_SHAPE)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            ac = (torch.autocast(device_type="cuda", dtype=amp)
                  if amp is not None else contextlib.nullcontext())
            with torch.no_grad(), ac:
                logits, wdl = net(x)
            compact = logits.gather(1, legal.long()).float()
            return torch.cat([compact, wdl_to_scalar(wdl.float()).unsqueeze(1)], 1)

        # Pinned host buffers: a copy from one can be queued without waiting,
        # and the copy back is then the only wait in a call.
        self.h_bits = torch.zeros(cap, c, dtype=torch.int64).pin_memory()
        self.h_scale = torch.zeros(cap, c, dtype=torch.float32).pin_memory()
        self.h_legal = torch.zeros(cap, WIDTH, dtype=torch.int32).pin_memory()
        self.h_out = torch.zeros(cap, WIDTH + 1, dtype=torch.float32).pin_memory()

        self.graphs = {}
        with torch.cuda.device(torch.device(device)):
            pool = torch.cuda.graph_pool_handle()
            for b in reversed(self.sizes):  # largest first, so smaller graphs reuse its memory
                bits = torch.zeros(b, c, dtype=torch.int64, device=device)
                scale = torch.zeros(b, c, dtype=torch.float32, device=device)
                legal = torch.zeros(b, WIDTH, dtype=torch.int32, device=device)
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(3):  # cuDNN picks its algorithms here, not in the graph
                        body(bits, scale, legal)
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    out = body(bits, scale, legal)
                self.graphs[b] = (graph, bits, scale, legal, out)
            torch.cuda.synchronize()

    def size_for(self, n: int) -> int:
        return self.sizes[bisect.bisect_left(self.sizes, n)]

    def __call__(self, bits: np.ndarray, scale: np.ndarray, legal: np.ndarray):
        n, width = legal.shape
        graph, d_bits, d_scale, d_legal, d_out = self.graphs[self.size_for(n)]
        self.h_bits[:n].copy_(torch.from_numpy(bits.view(np.int64)))
        self.h_scale[:n].copy_(torch.from_numpy(scale))
        self.h_legal[:n, :width].copy_(torch.from_numpy(legal))
        d_bits[:n].copy_(self.h_bits[:n], non_blocking=True)
        d_scale[:n].copy_(self.h_scale[:n], non_blocking=True)
        d_legal[:n].copy_(self.h_legal[:n], non_blocking=True)
        graph.replay()
        self.h_out[:n].copy_(d_out[:n])  # waits for the graph
        out = self.h_out[:n].numpy()
        # Copies: the pinned buffer is overwritten by the next call.
        return out[:, :width].copy(), out[:, WIDTH].copy()

    def dense(self, obs: np.ndarray, legal: np.ndarray):
        """The same call from float planes, for checking against the eager net.

        `obs` is `(N, C, H, W)` of zeros and one constant per plane, which is
        what the encoder writes; it is packed here the way the core packs it.
        """
        n, c = obs.shape[:2]
        flat = obs.reshape(n, c, -1)
        scale = flat.max(axis=2).astype(np.float32)
        weights = np.uint64(1) << np.arange(flat.shape[2], dtype=np.uint64)
        bits = ((flat != 0).astype(np.uint64) * weights).sum(axis=2, dtype=np.uint64)
        return self(bits, scale, legal)
