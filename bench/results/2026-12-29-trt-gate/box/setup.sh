#!/bin/bash
# On the box, after rent_bench.sh's `engine` and `lc0` parts: TensorRT, Lc0's net as ONNX,
# fastchess, the tests that need a card, what a search costs with Lc0's net through CUDA graphs
# and through TensorRT, and the speed of both engines with the same net.
E=$HOME/engine; PY=$E/.venv/bin/python; LC0=$HOME/lc0/build/release/lc0; NET=$HOME/lc0net/net.onnx
$E/.venv/bin/pip install -q onnx onnxruntime pytest tensorrt-cu13 2>&1 | tail -1
[ -s $NET ] || $LC0 leela2onnx --input=$HOME/lc0net/net.pb.gz --output=$NET > ~/lc0net/onnx.log 2>&1
[ -x ~/fastchess/fastchess ] || { git clone -q --depth 1 https://github.com/Disservin/fastchess ~/fastchess && make -C ~/fastchess -j 8 > ~/fastchess-build.log 2>&1; }
~/fastchess/fastchess --version
cd $E
$PY -c "import tensorrt, torch; print('tensorrt', tensorrt.__version__, 'torch', torch.__version__)"
echo "== tests"
$PY -m pytest -q tests/test_play_forward.py tests/test_lc0_net.py tests/test_eval_cache.py tests/test_pipeline.py 2>&1 | tail -12
for INF in graphs tensorrt; do
  echo "== profile, Lc0's net, $INF, cache on"
  $PY bench/search_profile.py --lc0-net $NET --device cuda --nodes 51200 --searches puct --leaves 32,64,128,256 --cache 1000000 --inference $INF 2>&1 | grep -E '^\{'
done
echo "== profile, Lc0's net, tensorrt with overlap, cache on"
$PY bench/search_profile.py --lc0-net $NET --device cuda --nodes 51200 --searches puct --leaves 32,64,128 --cache 1000000 --inference tensorrt --overlap 2>&1 | grep -E '^\{'
echo "== profile, our net, tensorrt, cache on"
$PY bench/search_profile.py --run run --device cuda --nodes 51200 --searches puct --leaves 64,128 --cache 1000000 --inference tensorrt 2>&1 | grep -E '^\{'
echo "== the tree alone"
PYTHONPATH=python:bench $PY bench/tree_cost.py --run run --device cuda --nodes 51200 --leaves 64,128 --repeat 3 2>&1 | tail -6
speed() { echo "== speed: $1"; shift; $PY bench/uci_speed.py --movetime 3000 "$@"; }
OURS="$PY -m chessbot.uci --lc0-net $NET --device cuda"
speed "ours with Lc0's net, graphs, 128 leaves" --option Leaves=128 -- $OURS
speed "ours with Lc0's net, tensorrt, 128 leaves" --option Inference=tensorrt --option Leaves=128 -- $OURS
speed "ours with Lc0's net, tensorrt, overlap, 64 leaves" --option Inference=tensorrt --option Overlap=true --option Leaves=64 -- $OURS
speed "ours with Lc0's net, tensorrt, overlap, 128 leaves" --option Inference=tensorrt --option Overlap=true --option Leaves=128 -- $OURS
speed "Lc0 with its net" -- $LC0 --weights=$HOME/lc0net/net.pb.gz
echo SETUP_DONE
