#!/bin/bash
# Clock matches on the box, one game at a time, the card to themselves. 5+0.05, the 8-move book,
# Lc0's 96x8 net in every engine. Usage: matches.sh <which> ...
#   gate TAG "OPTIONS"     100 games, our engine with those options against Lc0
#   pair TAG "A-OPTIONS" "B-OPTIONS" [rounds]   our engine against itself, 40 games by default
E=$HOME/engine; FC=$HOME/fastchess/fastchess; D=$HOME/matches; mkdir -p $D
PY=$E/.venv/bin/python; BOOK=$E/bench/openings-8moves-4000.epd; TC=${TC:-5+0.05}
LC0=$HOME/lc0/build/release/lc0
ours() { echo "-engine cmd=$PY args=\"-m chessbot.uci --lc0-net $HOME/lc0net/net.onnx --device cuda\" name=$1 option.Search=puct $2"; }
lc0() { echo "-engine cmd=$LC0 args=\"--weights=$HOME/lc0net/net.pb.gz\" name=lc0-96x8"; }
play() { # tag rounds seed engine-a engine-b
  mkdir -p $D/cwd-$1 && cd $D/cwd-$1 && eval "$FC $4 $5 -each tc=$TC -rounds $2 -games 2 -concurrency 1 -srand $3 \
    -openings file=$BOOK format=epd order=random -log file=/dev/null" > $D/$1.raw 2>&1
  echo "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1) | on time: $(grep -c 'on time' $D/$1.raw)" >> $D/matches.log
  tail -1 $D/matches.log
}
case $1 in
  gate) play gate_$2 ${4:-50} 9101 "$(ours ours-$2 "$3")" "$(lc0)" ;;
  pair) play pair_$2 ${5:-20} 9301 "$(ours a-$2 "$3")" "$(ours b-$2 "$4")" ;;
esac
echo "$(date '+%F %T') DONE $1 $2" >> $D/matches.log
