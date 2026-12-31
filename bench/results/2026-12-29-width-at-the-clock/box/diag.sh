#!/bin/bash
# 20 gate games a setting with the engine's own log, for nodes per move in real games.
E=$HOME/engine; FC=$HOME/fastchess/fastchess; D=$HOME/diag; mkdir -p $D
PY=$E/.venv/bin/python; BOOK=$E/bench/openings-8moves-4000.epd; LC0=$HOME/lc0/build/release/lc0
run() { # tag options
  rm -f $D/$1.log; mkdir -p $D/cwd-$1; cd $D/cwd-$1
  CHESSBOT_UCI_LOG=$D/$1.log $FC -engine cmd=$PY args="-m chessbot.uci --lc0-net $HOME/lc0net/net.onnx --device cuda" name=ours option.Search=puct $2 \
    -engine cmd=$LC0 args="--weights=$HOME/lc0net/net.pb.gz" name=lc0 -each tc=5+0.05 -rounds 10 -games 2 -concurrency 1 -srand 9101 \
    -openings file=$BOOK format=epd order=random -log file=/dev/null > $D/$1.raw 2>&1
  echo "$1: $(grep -c 'clock allowed' $D/$1.log) moves; $(grep -E '^Games' $D/$1.raw | tail -1)"
}
run p128 "option.Inference=tensorrt option.Leaves=128"
run ov256 "option.Inference=tensorrt option.Overlap=true option.Leaves=256"
run ov128 "option.Inference=tensorrt option.Overlap=true option.Leaves=128"
run p256 "option.Inference=tensorrt option.Leaves=256"
echo DIAG_DONE
