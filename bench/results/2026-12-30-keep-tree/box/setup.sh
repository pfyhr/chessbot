#!/bin/bash
# On the box, after rent_bench.sh's `engine` and `lc0` parts: TensorRT, Lc0's net as ONNX,
# fastchess, and the tests that need a card, the kept tree's among them.
E=$HOME/engine; PY=$E/.venv/bin/python; LC0=$HOME/lc0/build/release/lc0; NET=$HOME/lc0net/net.onnx
$E/.venv/bin/pip install -q onnx onnxruntime pytest tensorrt-cu13 2>&1 | tail -1
[ -s $NET ] || $LC0 leela2onnx --input=$HOME/lc0net/net.pb.gz --output=$NET > ~/lc0net/onnx.log 2>&1
[ -x ~/fastchess/fastchess ] || { git clone -q --depth 1 https://github.com/Disservin/fastchess ~/fastchess && make -C ~/fastchess -j 8 > ~/fastchess-build.log 2>&1; }
~/fastchess/fastchess --version
cd $E
echo "== tests"
$PY -m pytest -q tests/test_play_forward.py tests/test_lc0_net.py tests/test_eval_cache.py tests/test_keep_tree.py tests/test_uci_clock.py 2>&1 | tail -4
speed() { echo "== speed: $1"; shift; $PY bench/uci_speed.py --movetime 150 "$@"; }
OURS="$PY -m chessbot.uci --lc0-net $NET --device cuda"
speed "ours, tensorrt, 128 leaves" --option Inference=tensorrt --option Leaves=128 -- $OURS
speed "ours, tensorrt, 128 leaves, KeepTree" --option Inference=tensorrt --option Leaves=128 --option KeepTree=true -- $OURS
echo SETUP_DONE
