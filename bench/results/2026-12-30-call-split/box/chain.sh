#!/bin/bash
# The stages of one network call, Lc0's own network benchmark, then what 40 % more time is
# worth at the setting we play.
mkdir -p ~/matches
grep -q SETUP_DONE ~/setup.log || { echo "$(date "+%F %T") CHAIN_DONE (setup failed)" >> ~/matches/matches.log; exit 1; }
E=$HOME/engine; PY=$E/.venv/bin/python; LC0=$HOME/lc0/build/release/lc0
cd $E && $PY bench/call_split.py --lc0-net $HOME/lc0net/net.onnx > ~/split.log 2>&1
echo "SPLIT_DONE" >> ~/split.log
$LC0 backendbench --weights=$HOME/lc0net/net.pb.gz --backend=cuda-auto --start-batch-size=16 --batch-step=16 --max-batch-size=512 --batches=300 > ~/lc0bench.log 2>&1
echo "LC0BENCH_DONE" >> ~/lc0bench.log
P="option.Inference=tensorrt option.KeepTree=true option.EarlyStop=133 option.Leaves=128"
~/matches.sh odds time140 "$P" 7+0.07 5+0.05 100
echo "$(date "+%F %T") CHAIN_DONE" >> ~/matches/matches.log
