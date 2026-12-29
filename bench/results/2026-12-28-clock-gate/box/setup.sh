#!/bin/bash
# On the box, after rent_bench.sh's `engine` and `lc0` parts: Lc0's net as ONNX, fastchess,
# the tests that need a card, and the speed of both engines with the same net.
set -e
E=$HOME/engine; PY=$E/.venv/bin/python; LC0=$HOME/lc0/build/release/lc0
$E/.venv/bin/pip install -q onnx pytest 2>&1 | tail -1
[ -s ~/lc0net/net.onnx ] || $LC0 leela2onnx --input=$HOME/lc0net/net.pb.gz --output=$HOME/lc0net/net.onnx > ~/lc0net/onnx.log 2>&1
[ -x ~/fastchess/fastchess ] || { git clone -q --depth 1 https://github.com/Disservin/fastchess ~/fastchess && make -C ~/fastchess -j 8 > ~/fastchess-build.log 2>&1; }
~/fastchess/fastchess --version
cd $E
echo "== tests"
$PY -m pytest -q tests/test_play_forward.py tests/test_lc0_net.py tests/test_eval_cache.py 2>&1 | tail -6
echo "== ours with Lc0's net (graphs, default width)"
$PY bench/uci_speed.py --movetime 3000 -- $PY -m chessbot.uci --lc0-net $HOME/lc0net/net.onnx --device cuda
echo "== ours with Lc0's net, no cache"
$PY bench/uci_speed.py --movetime 3000 --option NNCacheSize=0 -- $PY -m chessbot.uci --lc0-net $HOME/lc0net/net.onnx --device cuda
echo "== Lc0 with its net"
$PY bench/uci_speed.py --movetime 3000 -- $LC0 --weights=$HOME/lc0net/net.pb.gz
echo SETUP_DONE
