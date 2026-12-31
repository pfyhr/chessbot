#!/bin/bash
# On the box after the time-use chain: the tree-threads build over ~/engine, its tests, speeds
# by leaves, overlap and threads, then two pair matches against the best setting so far.
E=$HOME/engine; PY=$E/.venv/bin/python; NET=$HOME/lc0net/net.onnx; LC0=$HOME/lc0/build/release/lc0
cd $E && . "$HOME/.cargo/env" && .venv/bin/maturin develop --release 2>&1 | tail -1
echo "== tests"
$PY -m pytest -q tests/test_tree_threads.py tests/test_keep_tree.py tests/test_uci_clock.py tests/test_play_forward.py 2>&1 | tail -3
OURS="$PY -m chessbot.uci --lc0-net $NET --device cuda"
for L in 128 256; do for O in false true; do for T in 1 2 3 4; do
  echo "== speed: leaves $L overlap $O threads $T"
  $PY bench/uci_speed.py --movetime 1000 --option Inference=tensorrt --option Leaves=$L --option Overlap=$O --option TreeThreads=$T -- $OURS
done; done; done
echo "== speed: lc0 defaults"; $PY bench/uci_speed.py --movetime 1000 -- $LC0 --weights=$HOME/lc0net/net.pb.gz
echo THREADS_SPEED_DONE
P="option.Inference=tensorrt option.Leaves=128 option.KeepTree=true option.EarlyStop=133"
~/matches.sh pair threads3 "$P option.TreeThreads=3" "$P" 100
~/matches.sh pair threads3-ov256 "option.Inference=tensorrt option.Leaves=256 option.Overlap=true option.KeepTree=true option.EarlyStop=133 option.TreeThreads=3" "$P" 100
echo "$(date "+%F %T") CHAIN2_DONE" >> ~/matches/matches.log
