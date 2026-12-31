#!/bin/bash
# After the match: the whole network call as one CUDA graph (AZ_TRT_ONE_GRAPH=1) against the
# call as it is: the card tests, the profile of a search, the speed of the engine.
E=$HOME/engine; PY=$E/.venv/bin/python; NET=$HOME/lc0net/net.onnx; cd $E
echo "== tests, one graph"
AZ_TRT_ONE_GRAPH=1 $PY -m pytest -q tests/test_play_forward.py tests/test_lc0_net.py 2>&1 | tail -12
for m in 0 1; do
  for o in "" "--overlap"; do
    echo "== profile, one graph $m $o"
    AZ_TRT_ONE_GRAPH=$m $PY bench/search_profile.py --lc0-net $NET --inference tensorrt --searches puct --nodes 51200 --cache 1000000 --phases --leaves 128,256 $o 2>&1 | tail -9
  done
  echo "== speed, one graph $m"
  AZ_TRT_ONE_GRAPH=$m $PY bench/uci_speed.py --movetime 1000 --option Inference=tensorrt --option Leaves=128 -- $PY -m chessbot.uci --lc0-net $NET --device cuda 2>&1 | tail -7
done
echo POST_DONE
