#!/bin/bash
# Clock matches on the box, one game at a time, the card to themselves. The 8-move book,
# Lc0's 96x8 net in every engine.
#   odds TAG "OPTIONS" TC-A TC-B [rounds]   our engine against itself, A on TC-A and B on TC-B
E=$HOME/engine; FC=$HOME/fastchess/fastchess; D=$HOME/matches; mkdir -p $D
PY=$E/.venv/bin/python; BOOK=$E/bench/openings-8moves-4000.epd
ours() { echo "-engine cmd=$PY args=\"-m chessbot.uci --lc0-net $HOME/lc0net/net.onnx --device cuda\" name=$1 tc=$3 option.Search=puct $2"; }
play() { # tag rounds seed engine-a engine-b
  mkdir -p $D/cwd-$1 && cd $D/cwd-$1 && eval "$FC $4 $5 -rounds $2 -games 2 -concurrency 1 -srand $3 \
    -openings file=$BOOK format=epd order=random -log file=/dev/null" > $D/$1.raw 2>&1
  echo "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1) | on time: $(grep -c 'on time' $D/$1.raw)" >> $D/matches.log
  tail -1 $D/matches.log
}
case $1 in
  odds) play odds_$2 ${6:-20} 9401 "$(ours a-$2 "$3" $4)" "$(ours b-$2 "$3" $5)" ;;
esac
echo "$(date '+%F %T') DONE $1 $2" >> $D/matches.log
