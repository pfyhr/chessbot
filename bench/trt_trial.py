"""What a network call would cost through TensorRT, against the CUDA graphs.

A trial, not a path the engine has: the folded half-precision network is
exported to ONNX, one TensorRT engine is built per batch size, and a call is
timed with the planes already on the card. The graphed PyTorch call
(`play_forward.PlayForward`) is timed beside it, from packed planes as the
engine sends them, so its figure carries the unpack, the gather and the two
copies that TensorRT's does not: about 0.03 ms.

Needs a CUDA card and `pip install tensorrt-cu13 onnx` (the wheel that
matches the PyTorch build's CUDA).

Usage: python bench/trt_trial.py --run RUN [--batches 1,8,32,128,256]
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import chessbot_core as cc
from chessbot.net import net_from_checkpoint
from chessbot.play_forward import PlayForward, fold_batchnorm


def build(trt, onnx_bytes: bytes, batch: int, logger):
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_bytes):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    shape = (batch, *cc.OBS_SHAPE)
    profile.set_shape("planes", shape, shape, shape)
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT did not build an engine")
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    return engine, engine.create_execution_context()


def timed(call, reps: int = 400) -> float:
    for _ in range(30):
        call()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        call()
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - t0) / reps


def main():
    import tensorrt as trt

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--batches", default="1,8,32,128,256")
    a = ap.parse_args()
    batches = [int(b) for b in a.batches.split(",")]

    planes, h, w = cc.OBS_SHAPE
    path = sorted(a.run.glob("gen*.pt"))[-1]
    net, arch = net_from_checkpoint(path, planes, (h, w), cc.POLICY_LEN, "cuda")
    net.eval()
    half = fold_batchnorm(net).half()
    print(json.dumps(dict(net=path.name, arch=arch, tensorrt=trt.__version__,
                          torch=torch.__version__)), flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / "net.onnx"
        example = torch.zeros(2, planes, h, w, device="cuda", dtype=torch.float16)
        torch.onnx.export(
            half, example, str(onnx_path), input_names=["planes"],
            output_names=["logits", "wdl"], opset_version=17, dynamo=False,
            dynamic_axes={"planes": {0: "n"}, "logits": {0: "n"}, "wdl": {0: "n"}},
        )
        onnx_bytes = onnx_path.read_bytes()

    graphs = PlayForward(net, "cuda", batches)
    logger = trt.Logger(trt.Logger.WARNING)
    rng = np.random.default_rng(0)
    for b in batches:
        t0 = time.perf_counter()
        engine, ctx = build(trt, onnx_bytes, b, logger)
        built = time.perf_counter() - t0
        x = torch.from_numpy(rng.integers(0, 2, (b, planes, h, w)).astype(np.float16)).to("cuda")
        logits = torch.empty(b, cc.POLICY_LEN, device="cuda", dtype=torch.float16)
        wdl = torch.empty(b, 3, device="cuda", dtype=torch.float16)
        ctx.set_input_shape("planes", tuple(x.shape))
        for name, t in (("planes", x), ("logits", logits), ("wdl", wdl)):
            ctx.set_tensor_address(name, t.data_ptr())
        stream = torch.cuda.current_stream().cuda_stream

        def call():
            ctx.execute_async_v3(stream)
            torch.cuda.synchronize()

        call()
        with torch.no_grad():
            want_logits, want_wdl = net(x.float())
        packed = (np.zeros((b, planes), np.uint64), np.zeros((b, planes), np.float32),
                  np.zeros((b, 35), np.int32))
        print(json.dumps(dict(
            batch=b,
            tensorrt_ms=round(timed(call), 4),
            graphs_ms=round(timed(lambda: graphs(*packed)), 4),
            build_s=round(built, 1),
            layers=engine.num_layers,
            max_logit_diff=round(float((logits.float() - want_logits).abs().max()), 4),
            max_wdl_diff=round(float((wdl.float() - want_wdl).abs().max()), 4),
        )), flush=True)


if __name__ == "__main__":
    main()
