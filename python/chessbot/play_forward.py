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
  per call;
- `launch` and `collect`, so the engine can walk the tree for the next call
  while the card works on this one.

The legal-move gather sits inside the graph. A graph needs fixed shapes, so
every row is gathered `WIDTH` wide and the caller reads the columns it asked
for; the columns past a batch's own width hold indices left from earlier
calls, which are valid and ignored.
"""

from __future__ import annotations

import bisect
import contextlib
import copy
import hashlib
import importlib
import os
import re
import tempfile
import warnings
from pathlib import Path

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
                 channels_last: bool = True, fold: bool = True, compile_: bool = False):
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
        if compile_:
            # Fuses runs of small element-wise layers into one kernel each.
            # Every batch size is compiled separately, in the warm-up below,
            # and past its limit of recompilations (8) the compiler quietly
            # runs the rest uncompiled: make room for every size.
            cfg = importlib.import_module("torch._dynamo.config")
            name = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, name, max(getattr(cfg, name), len(self.sizes) + 4))
            net = torch.compile(net, dynamic=False)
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

        # Pinned host buffers: a copy to or from one can be queued without
        # waiting. Two sets, taken in turn, so that a second call can be
        # launched while the first is still on the card (`launch`, `collect`).
        self.host = [
            (torch.zeros(cap, c, dtype=torch.int64).pin_memory(),
             torch.zeros(cap, c, dtype=torch.float32).pin_memory(),
             torch.zeros(cap, WIDTH, dtype=torch.int32).pin_memory(),
             torch.zeros(cap, WIDTH + 1, dtype=torch.float32).pin_memory())
            for _ in range(2)
        ]
        self.busy = [False, False]
        self.turn = 0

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
                self.graphs[b] = (graph.replay, bits, scale, legal, out)
            torch.cuda.synchronize()

    def size_for(self, n: int) -> int:
        return self.sizes[bisect.bisect_left(self.sizes, n)]

    def launch(self, bits: np.ndarray, scale: np.ndarray, legal: np.ndarray):
        """Queue a call on the card and return at once with a ticket for
        `collect`.

        Everything is queued on one stream, so calls run in the order they
        were launched and a graph's buffers are never written while it runs.
        At most two calls may be out: each holds one set of host buffers
        until it is collected.
        """
        n, width = legal.shape
        k = self.turn
        if self.busy[k]:
            raise RuntimeError("two calls are out already; collect the older one first")
        self.busy[k], self.turn = True, 1 - k
        h_bits, h_scale, h_legal, h_out = self.host[k]
        run, d_bits, d_scale, d_legal, d_out = self.graphs[self.size_for(n)]
        h_bits[:n].copy_(torch.from_numpy(bits.view(np.int64)))
        h_scale[:n].copy_(torch.from_numpy(scale))
        h_legal[:n, :width].copy_(torch.from_numpy(legal))
        with self.on_stream():
            d_bits[:n].copy_(h_bits[:n], non_blocking=True)
            d_scale[:n].copy_(h_scale[:n], non_blocking=True)
            d_legal[:n].copy_(h_legal[:n], non_blocking=True)
            run()
            h_out[:n].copy_(d_out[:n], non_blocking=True)
            done = torch.cuda.Event()
            done.record()
        return k, n, width, done

    def on_stream(self):
        """The stream every call is queued on: the default one here."""
        return contextlib.nullcontext()

    def collect(self, ticket):
        """Wait for a launched call: the legal logits and the values."""
        k, n, width, done = ticket
        done.synchronize()
        self.busy[k] = False
        out = self.host[k][3][:n].numpy()
        # Copies: the pinned buffer is overwritten by a later call.
        return out[:, :width].copy(), out[:, WIDTH].copy()

    def __call__(self, bits: np.ndarray, scale: np.ndarray, legal: np.ndarray):
        return self.collect(self.launch(bits, scale, legal))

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


# TensorRT's fixed cost is low enough that padding a small call up to the next
# of a few sizes costs nothing to speak of, and each size is an engine to build.
TRT_SIZES = (1, 8, 32, 64, 128, 192, 256, 384, 512, 768, 1024)


def cache_dir() -> Path:
    return Path(os.environ.get("CHESSBOT_CACHE", "~/.cache/chessbot")).expanduser()


class Cut:
    """A network cut in three for `TrtForward`.

    `core` is the part TensorRT runs: planes in, two outputs. `before` makes
    its input from our planes, and with it whatever `after` has to know of
    the position; `after` turns the two outputs into our policy logits and
    win/draw/loss logits. For our own net the core is all of it and the other
    two do nothing. For an Lc0 net they are its translation
    (`lc0_net.Lc0Module`): Lc0's planes going in, its policy at our indices
    coming out.
    """

    def __init__(self, net: nn.Module):
        from .lc0_net import LC0_PLANES, Lc0Core, Lc0Module

        self.lc0 = isinstance(net, Lc0Module)
        if self.lc0:
            self.net = copy.deepcopy(net).eval()
            self.core: nn.Module = Lc0Core(self.net)
            self.planes = LC0_PLANES
        else:
            self.net = fold_batchnorm(net)
            self.core = self.net
            self.planes = cc.OBS_SHAPE[0]

    def before(self, obs: torch.Tensor):
        if self.lc0:
            return self.net.planes(obs), self.net.marks(obs)
        return obs, None

    def after(self, first: torch.Tensor, second: torch.Tensor, marks):
        if self.lc0:
            return self.net.finish(first, second, marks)
        return first, second


def onnx_of(core: nn.Module, example: torch.Tensor) -> bytes:
    """`core` as an ONNX file with any number of rows: `planes` in, `policy`
    and `value` out, in the type of `example`."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "net.onnx"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(
                core, example, str(path), input_names=["planes"],
                output_names=["policy", "value"], opset_version=17, dynamo=False,
                dynamic_axes={"planes": {0: "n"}, "policy": {0: "n"}, "value": {0: "n"}},
            )
        return path.read_bytes()


class TrtForward(PlayForward):
    """`PlayForward` with the network itself run by TensorRT.

    The graphed PyTorch call replays about 120 small kernels and takes 0.3 ms
    before it has computed anything. TensorRT fuses the same network into
    about 50 layers: 0.17 ms for 32 positions against 0.41, 0.34 ms for 256
    against 0.83 (`bench/trt_trial.py`, RTX 5090). Unpacking the planes and
    gathering the legal logits stay in PyTorch, either side of the TensorRT
    call, and the three are recorded together as one CUDA graph. An Lc0 net's
    translation goes into the same two steps (`Cut`).

    One engine is built per batch size, in a couple of seconds each, and kept
    under `cache_dir()` keyed by the weights, the size, the TensorRT version
    and the card, so only the first start with a net pays for it.

    Needs `tensorrt` (the wheel for PyTorch's CUDA version) and `onnx`.
    """

    def __init__(self, net: nn.Module, device: str, sizes):
        if not device.startswith("cuda"):
            raise ValueError(f"TensorRT needs a CUDA device, not {device!r}")
        import tensorrt as trt

        c, h, w = cc.OBS_SHAPE
        self.device, self.precision = device, "fp16"
        cut = Cut(net)
        # Kept for the same reason as in `PlayForward`: nothing below holds a
        # reference to memory, only addresses. The core shares its weights.
        self.net = cut.net.half()
        self.sizes = sorted(set(sizes))
        self.cap = cap = self.sizes[-1]
        self.host = [
            (torch.zeros(cap, c, dtype=torch.int64).pin_memory(),
             torch.zeros(cap, c, dtype=torch.float32).pin_memory(),
             torch.zeros(cap, WIDTH, dtype=torch.int32).pin_memory(),
             torch.zeros(cap, WIDTH + 1, dtype=torch.float32).pin_memory())
            for _ in range(2)
        ]
        self.busy = [False, False]
        self.turn = 0

        example = torch.zeros(2, cut.planes, h, w, device=device, dtype=torch.float16)
        with torch.no_grad():
            widths = [t.shape[1] for t in cut.core(example)]
        onnx_bytes = onnx_of(cut.core, example)
        tag = hashlib.sha256(onnx_bytes).hexdigest()[:16]
        card = re.sub(r"[^A-Za-z0-9]+", "-", torch.cuda.get_device_name(torch.device(device)))
        plans = cache_dir() / "trt"
        plans.mkdir(parents=True, exist_ok=True)
        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)

        # Unpacking, the engine and the gathering are recorded as one CUDA graph, so a call
        # is one launch instead of two graphs either side of TensorRT's own queueing: 3 to
        # 8 % more nodes a second (`bench/results/2026-12-30-call-split`). The engine is
        # then built without auxiliary streams, which a recording on one stream cannot
        # follow. AZ_TRT_ONE_GRAPH=0 keeps the three launches, for `bench/call_split.py`.
        one_graph = os.environ.get("AZ_TRT_ONE_GRAPH", "1") != "0"
        self.one_graph = one_graph

        def plan_for(b: int) -> bytes:
            kind = "-aux0" if one_graph else ""
            file = plans / f"{tag}-b{b}-trt{trt.__version__}-{card}{kind}.plan"
            if file.exists():
                return file.read_bytes()
            builder = trt.Builder(logger)
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
            parser = trt.OnnxParser(network, logger)
            if not parser.parse(onnx_bytes):
                raise RuntimeError("; ".join(str(parser.get_error(i))
                                             for i in range(parser.num_errors)))
            config = builder.create_builder_config()
            profile = builder.create_optimization_profile()
            shape = (b, cut.planes, h, w)
            profile.set_shape("planes", shape, shape, shape)
            config.add_optimization_profile(profile)
            if one_graph:
                config.max_aux_streams = 0
            plan = builder.build_serialized_network(network, config)
            if plan is None:
                raise RuntimeError(f"TensorRT built no engine for {b} positions")
            plan = bytes(plan)
            part = file.with_suffix(f".{os.getpid()}.part")
            part.write_bytes(plan)
            part.replace(file)  # whole or absent: two engines may start at once
            return plan

        def unpack(bits, scale, x, marks):
            planes, known = cut.before(unpack_obs(bits, scale, cc.OBS_SHAPE))
            x.copy_(planes)
            if marks is not None:
                marks.copy_(known)

        def gather(first, second, legal, marks):
            logits, wdl = cut.after(first, second, marks)
            compact = logits.gather(1, legal.long()).float()
            return torch.cat([compact, wdl_to_scalar(wdl.float()).unsqueeze(1)], 1)

        def captured(fn, *args):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    fn(*args)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                out = fn(*args)
            return graph, out

        self.graphs, self.keep = {}, []
        with torch.cuda.device(torch.device(device)):
            self.stream = torch.cuda.Stream()
            handle = self.stream.cuda_stream
            pool = torch.cuda.graph_pool_handle()
            for b in reversed(self.sizes):
                engine = runtime.deserialize_cuda_engine(plan_for(b))
                ctx = engine.create_execution_context()
                bits = torch.zeros(b, c, dtype=torch.int64, device=device)
                scale = torch.zeros(b, c, dtype=torch.float32, device=device)
                legal = torch.zeros(b, WIDTH, dtype=torch.int32, device=device)
                x = torch.zeros(b, cut.planes, h, w, dtype=torch.float16, device=device)
                first = torch.zeros(b, widths[0], dtype=torch.float16, device=device)
                second = torch.zeros(b, widths[1], dtype=torch.float16, device=device)
                # What an Lc0 net's translation carries past the engine.
                marks = torch.zeros(b, 9, dtype=torch.bool, device=device) if cut.lc0 else None
                ctx.set_input_shape("planes", (b, cut.planes, h, w))
                for name, t in (("planes", x), ("policy", first), ("value", second)):
                    ctx.set_tensor_address(name, t.data_ptr())
                if one_graph:
                    def whole(ctx=ctx, bits=bits, scale=scale, x=x, marks=marks,
                              first=first, second=second, legal=legal):
                        unpack(bits, scale, x, marks)
                        # Whatever stream is current: the side stream while warming up
                        # and recording, never the engine's own.
                        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
                        return gather(first, second, legal, marks)

                    graph, out = captured(whole)
                    self.graphs[b] = (graph.replay, bits, scale, legal, out)
                    self.keep.append((engine, ctx, x, first, second, marks, graph, None))
                    continue
                before, _ = captured(unpack, bits, scale, x, marks)
                after, out = captured(gather, first, second, legal, marks)

                def run(before=before, ctx=ctx, after=after):
                    before.replay()
                    ctx.execute_async_v3(handle)
                    after.replay()

                self.graphs[b] = (run, bits, scale, legal, out)
                self.keep.append((engine, ctx, x, first, second, marks, before, after))
            torch.cuda.synchronize()

    def on_stream(self):
        # TensorRT adds a wait to every call queued on the default stream.
        return torch.cuda.stream(self.stream)
