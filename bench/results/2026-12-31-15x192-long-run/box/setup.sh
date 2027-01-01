#!/bin/bash
# On the box after training (engine = the call-profile tree): TensorRT, fastchess, the card
# tests, then the speed of each net at 128 leaves.
E=$HOME/engine; PY=$E/.venv/bin/python
$E/.venv/bin/pip install -q onnx onnxruntime pytest tensorrt-cu13 2>&1 | tail -1
[ -x ~/fastchess/fastchess ] || { git clone -q --depth 1 https://github.com/Disservin/fastchess ~/fastchess && make -C ~/fastchess -j 8 > ~/fastchess-build.log 2>&1; }
~/fastchess/fastchess --version
for t in 340 680 1020; do mkdir -p ~/nets/n3-$t; cp ~/runs/n3/res-15x192/branch_${t}M.pt ~/nets/n3-$t/gen1.pt; done
cd $E
echo "== card tests"
$PY -m pytest -q tests/test_play_forward.py tests/test_lc0_net.py 2>&1 | tail -12
for N in n3-340 n3-680 n3-1020 n2-1020; do
  echo "== speed: $N, 128 leaves, TensorRT"
  $PY bench/uci_speed.py --movetime 1000 --option Generation=1 --option Search=puct --option Inference=tensorrt --option Leaves=128 -- $PY -m chessbot.uci --run $HOME/nets/$N --device cuda 2>&1 | tail -7
done
echo "== speed: Lc0's 96x8 net in our engine, 128 leaves, TensorRT"
$PY bench/uci_speed.py --movetime 1000 --option Inference=tensorrt --option Leaves=128 -- $PY -m chessbot.uci --lc0-net $HOME/lc0net/net.onnx --device cuda 2>&1 | tail -7
echo SETUP_DONE
