#!/bin/bash
# On the box, after rent_bench.sh's `engine` and `lc0` parts (the call-profile tree built from
# scratch): TensorRT, Lc0's net as ONNX, fastchess, a check of the build, one speed line each.
E=$HOME/engine; PY=$E/.venv/bin/python; LC0=$HOME/lc0/build/release/lc0; NET=$HOME/lc0net/net.onnx
$E/.venv/bin/pip install -q onnx onnxruntime pytest tensorrt-cu13 2>&1 | tail -1
[ -s $NET ] || $LC0 leela2onnx --input=$HOME/lc0net/net.pb.gz --output=$NET > ~/lc0net/onnx.log 2>&1
[ -x ~/fastchess/fastchess ] || { git clone -q --depth 1 https://github.com/Disservin/fastchess ~/fastchess && make -C ~/fastchess -j 8 > ~/fastchess-build.log 2>&1; }
~/fastchess/fastchess --version
cd $E
$PY -c "import chessbot_core as c, chessbot.uci; c.set_tree_awake_ms; print('build has the level walk')" || { echo SETUP_FAILED; exit 1; }
[ -s bench/call_split.py ] || { echo "SETUP_FAILED: no call_split.py"; exit 1; }
OURS="$PY -m chessbot.uci --lc0-net $NET --device cuda"
echo "== speed: Leaves=128"
$PY bench/uci_speed.py --movetime 1000 --option Inference=tensorrt --option Leaves=128 -- $OURS
echo "== speed: lc0 at its defaults"
$PY bench/uci_speed.py --movetime 1000 -- $LC0 --weights=$HOME/lc0net/net.pb.gz
echo SETUP_DONE
