#!/bin/bash
# Clock matches on the box, one game at a time, the card to themselves. 5+0.05, the 8-move book.
E=$HOME/engine; FC=$HOME/fastchess/fastchess; D=$HOME/matches; mkdir -p $D
PY=$E/.venv/bin/python; BOOK=$E/bench/openings-8moves-4000.epd; TC=${TC:-5+0.05}
LC0=$HOME/lc0/build/release/lc0
# Our engine with Lc0's net, and with ours (warm-A2). PUCT, graphs, the default call width.
lc0net() { echo "-engine cmd=$PY args=\"-m chessbot.uci --lc0-net $HOME/lc0net/net.onnx --device cuda\" name=$1 option.Search=puct $2"; }
a2() { echo "-engine cmd=$PY args=\"-m chessbot.uci --run $E/run --device cuda\" name=$1 option.Generation=1 option.Search=puct $2"; }
lc0() { echo "-engine cmd=$LC0 args=\"--weights=$HOME/lc0net/net.pb.gz\" name=lc0-96x8"; }
play() { # tag rounds seed engine-a engine-b
  mkdir -p $D/cwd-$1 && cd $D/cwd-$1 && eval "$FC $4 $5 -each tc=$TC -rounds $2 -games 2 -concurrency 1 -srand $3 \
    -openings file=$BOOK format=epd order=random -log file=/dev/null" > $D/$1.raw 2>&1
  echo "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1) | on time: $(grep -c 'on time' $D/$1.raw)" >> $D/matches.log
  tail -1 $D/matches.log
}
# The gate: the two engines with the same net.
play gate_lc0net_vs_lc0 50 9101 "$(lc0net ours-lc0net)" "$(lc0)"
# What the cache is worth at a clock, our net in both.
play a2_cache_vs_none 50 9102 "$(a2 a2-cache)" "$(a2 a2-none option.NNCacheSize=0)"
# The whole distance: our engine with our net against Lc0.
play a2_vs_lc0 20 9103 "$(a2 a2)" "$(lc0)"
echo "$(date '+%F %T') MATCHES_DONE" >> $D/matches.log
