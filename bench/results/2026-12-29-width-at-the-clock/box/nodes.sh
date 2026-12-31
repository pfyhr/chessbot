#!/bin/bash
# Equal-node matches on the box, one game at a time: is our search as good as Lc0's per node when
# the calls are wide?  nodes.sh TAG NODES-OURS "OUR-OPTIONS" NODES-LC0   (Lc0's 96x8 net in both;
# Lc0 with smart pruning off, so it searches the nodes it is given)
#          nodes.sh lc0 TAG NODES-A NODES-B   Lc0 against itself, for what a factor in nodes is worth
E=$HOME/engine; FC=$HOME/fastchess/fastchess; D=$HOME/matches; mkdir -p $D
PY=$E/.venv/bin/python; BOOK=$E/bench/openings-8moves-4000.epd; LC0=$HOME/lc0/build/release/lc0
ours() { echo "-engine cmd=$PY args=\"-m chessbot.uci --lc0-net $HOME/lc0net/net.onnx --device cuda\" name=$1 option.Search=puct $2 nodes=$3"; }
lc0() { echo "-engine cmd=$LC0 args=\"--weights=$HOME/lc0net/net.pb.gz --smart-pruning-factor=0\" name=$1 nodes=$2"; }
play() { # tag engine-a engine-b
  mkdir -p $D/cwd-$1 && cd $D/cwd-$1 && eval "$FC $2 $3 -rounds 50 -games 2 -concurrency 1 -srand 9101 \
    -openings file=$BOOK format=epd order=random -log file=/dev/null" > $D/$1.raw 2>&1
  echo "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1)" >> $D/matches.log
  tail -1 $D/matches.log
}
if [ "$1" = lc0 ]; then play nodes_lc0_$2 "$(lc0 lc0-$3 $3)" "$(lc0 lc0-$4 $4)"
else play nodes_$1 "$(ours ours-$1 "$3" $2)" "$(lc0 lc0-96x8 $4)"; fi
