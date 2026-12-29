#!/bin/bash
# After the gate matches: our own nets at the same clock, with the engine settings given as $1.
# The arm trained on positions off the game line (net-diagnosis, 2026-12-29) against warm-A2,
# 100 games: what that training is worth at a clock on this box. Then that arm against Lc0 with
# its 96x8 net, 40 games: the whole distance, engine and net together.
E=$HOME/engine; FC=$HOME/fastchess/fastchess; D=$HOME/matches; PY=$E/.venv/bin/python
BOOK=$E/bench/openings-8moves-4000.epd; TC=${TC:-5+0.05}; LC0=$HOME/lc0/build/release/lc0
until grep -q CHAIN_DONE $D/matches.log 2>/dev/null; do sleep 5; done
net() { echo "-engine cmd=$PY args=\"-m chessbot.uci --run $E/$2 --device cuda\" name=$1 option.Generation=1 option.Search=puct $3"; }
lc0() { echo "-engine cmd=$LC0 args=\"--weights=$HOME/lc0net/net.pb.gz\" name=lc0-96x8"; }
play() { # tag rounds seed engine-a engine-b
  mkdir -p $D/cwd-$1 && cd $D/cwd-$1 && eval "$FC $4 $5 -each tc=$TC -rounds $2 -games 2 -concurrency 1 -srand $3 \
    -openings file=$BOOK format=epd order=random -log file=/dev/null" > $D/$1.raw 2>&1
  echo "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1) | on time: $(grep -c 'on time' $D/$1.raw)" >> $D/matches.log
}
# A net's TensorRT engines are built the first time it is loaded: do that before a clock runs.
WARM=$(for o in $1; do printf -- "--option %s " "${o#option.}"; done)
for RUN in run-offline run; do
  (cd $E && $PY bench/uci_speed.py --movetime 300 $WARM -- $PY -m chessbot.uci --run $E/$RUN --device cuda) > $D/warm-$RUN.txt 2>&1
done
play offline_vs_a2 50 9104 "$(net offline run-offline "$1")" "$(net a2 run "$1")"
play offline_vs_lc0 20 9103 "$(net offline run-offline "$1")" "$(lc0)"
echo "$(date '+%F %T') OWN_DONE" >> $D/matches.log
