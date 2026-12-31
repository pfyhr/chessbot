#!/bin/bash
# On the box, after rent_bench.sh's `engine` and `lc0` parts (the tree-threads tree built from
# scratch): TensorRT, Lc0's net as ONNX, fastchess, a check that the build has the new walk,
# the tests that need a card, and the speed of each setting.
E=$HOME/engine; PY=$E/.venv/bin/python; LC0=$HOME/lc0/build/release/lc0; NET=$HOME/lc0net/net.onnx
$E/.venv/bin/pip install -q onnx onnxruntime pytest tensorrt-cu13 2>&1 | tail -1
[ -s $NET ] || $LC0 leela2onnx --input=$HOME/lc0net/net.pb.gz --output=$NET > ~/lc0net/onnx.log 2>&1
[ -x ~/fastchess/fastchess ] || { git clone -q --depth 1 https://github.com/Disservin/fastchess ~/fastchess && make -C ~/fastchess -j 8 > ~/fastchess-build.log 2>&1; }
~/fastchess/fastchess --version
cd $E
$PY -c "import chessbot_core as c, chessbot.uci; c.set_tree_awake_ms; print('build has the level walk')" || { echo SETUP_FAILED; exit 1; }
echo "== tests"
$PY -m pytest -q tests/test_tree_threads.py tests/test_collisions.py tests/test_keep_tree.py tests/test_uci_clock.py tests/test_play_forward.py tests/test_lc0_net.py tests/test_eval_cache.py 2>&1 | tail -6
OURS="$PY -m chessbot.uci --lc0-net $NET --device cuda"
speed() { echo "== speed: $*"; a=(); for o in "$@"; do a+=(--option "$o"); done
  $PY bench/uci_speed.py --movetime 1000 --option Inference=tensorrt "${a[@]}" -- $OURS; }
speed Leaves=128
speed Leaves=128 TreeThreads=3
speed Leaves=128 Overlap=true
speed Leaves=128 Overlap=true TreeThreads=3
speed Leaves=256 Overlap=true
speed Leaves=256 Overlap=true TreeThreads=3
speed Leaves=256 Overlap=true TreeThreads=4
speed Leaves=256 Overlap=true TreeThreads=3 Collisions=12
speed Leaves=256 Overlap=true TreeThreads=4 Collisions=12
echo "== speed: lc0 at its defaults"
$PY bench/uci_speed.py --movetime 1000 -- $LC0 --weights=$HOME/lc0net/net.pb.gz
echo SETUP_DONE
