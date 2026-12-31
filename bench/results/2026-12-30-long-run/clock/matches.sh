#!/bin/bash
# Clock matches between nets in our engine, one game at a time. 5+0.05, the 8-move book.
#   matches.sh TAG NET-A NET-B [rounds]     a net is a folder under ~/nets, or "lc0" for
#   Lc0's 96x8 net (~/lc0net/net.onnx)
E=$HOME/engine; FC=$HOME/fastchess/fastchess; D=$HOME/matches; mkdir -p $D
PY=$E/.venv/bin/python; BOOK=$E/bench/openings-8moves-4000.epd
O="option.Inference=tensorrt option.Leaves=128 option.KeepTree=true option.EarlyStop=133"
ours() {
  if [ "$1" = lc0 ]; then echo "-engine cmd=$PY args=\"-m chessbot.uci --lc0-net $HOME/lc0net/net.onnx --device cuda\" name=lc0-96x8 $O"
  else echo "-engine cmd=$PY args=\"-m chessbot.uci --run $HOME/nets/$1 --device cuda\" name=$1 option.Generation=1 option.Search=puct $O"; fi
}
mkdir -p $D/cwd-$1 && cd $D/cwd-$1 && eval "$FC $(ours $2) $(ours $3) -each tc=5+0.05 -rounds ${4:-100} -games 2 -concurrency 1 -srand 9402 \
  -openings file=$BOOK format=epd order=random -log file=/dev/null" > $D/$1.raw 2>&1
echo "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1) | on time: $(grep -c 'on time' $D/$1.raw) faults: $(grep -ciE 'disconnect|illegal move|stall' $D/$1.raw)" >> $D/matches.log
