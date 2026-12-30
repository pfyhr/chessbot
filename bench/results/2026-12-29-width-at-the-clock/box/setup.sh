#!/bin/bash
# On the box, after rent_bench.sh's `engine` and `lc0` parts: TensorRT, Lc0's net as ONNX,
# fastchess, the card tests, and what overlap costs and gives at 128, 256 and 384 leaves.
E=$HOME/engine; PY=$E/.venv/bin/python; LC0=$HOME/lc0/build/release/lc0; NET=$HOME/lc0net/net.onnx
$E/.venv/bin/pip install -q onnx onnxruntime pytest tensorrt-cu13 2>&1 | tail -1
[ -s $NET ] || $LC0 leela2onnx --input=$HOME/lc0net/net.pb.gz --output=$NET > ~/lc0net/onnx.log 2>&1
[ -x ~/fastchess/fastchess ] || { git clone -q --depth 1 https://github.com/Disservin/fastchess ~/fastchess && make -C ~/fastchess -j 8 > ~/fastchess-build.log 2>&1; }
~/fastchess/fastchess --version
cd $E
$PY -c "import tensorrt, torch; print('tensorrt', tensorrt.__version__, 'torch', torch.__version__)"
echo "== tests"
$PY -m pytest -q tests/test_play_forward.py tests/test_lc0_net.py tests/test_eval_cache.py tests/test_pipeline.py 2>&1 | tail -4
echo "== profile, Lc0's net, tensorrt, cache on"
$PY bench/search_profile.py --lc0-net $NET --device cuda --nodes 51200 --searches puct --leaves 128,256,384 --cache 1000000 --inference tensorrt 2>&1 | grep -E '^\{'
echo "== profile, Lc0's net, tensorrt with overlap, cache on"
$PY bench/search_profile.py --lc0-net $NET --device cuda --nodes 51200 --searches puct --leaves 64,128,256,384 --cache 1000000 --inference tensorrt --overlap 2>&1 | grep -E '^\{'
echo "== the same at 204,800 nodes"
$PY bench/search_profile.py --lc0-net $NET --device cuda --nodes 204800 --searches puct --leaves 128,256 --cache 1000000 --inference tensorrt --overlap 2>&1 | grep -E '^\{'
speed() { echo "== speed: $1"; shift; $PY bench/uci_speed.py --movetime ${MT:-3000} "$@"; }
OURS="$PY -m chessbot.uci --lc0-net $NET --device cuda"
for MT in 150 3000; do
  export MT; echo "==== movetime $MT"
  speed "ours, tensorrt, 128 leaves" --option Inference=tensorrt --option Leaves=128 -- $OURS
  speed "ours, tensorrt, 256 leaves" --option Inference=tensorrt --option Leaves=256 -- $OURS
  speed "ours, tensorrt, overlap, 128 leaves" --option Inference=tensorrt --option Overlap=true --option Leaves=128 -- $OURS
  speed "ours, tensorrt, overlap, 256 leaves" --option Inference=tensorrt --option Overlap=true --option Leaves=256 -- $OURS
  speed "ours, tensorrt, overlap, 384 leaves" --option Inference=tensorrt --option Overlap=true --option Leaves=384 -- $OURS
  speed "Lc0 with its net" -- $LC0 --weights=$HOME/lc0net/net.pb.gz
done
echo SETUP_DONE
