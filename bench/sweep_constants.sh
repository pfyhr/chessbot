#!/bin/bash
# Search-constant sweep at fixed nodes on saturn: each variant against the defaults
# (CVisit 50, CScale 0.1, RootActions 32). warm-A2, 400 nodes a move, RootNoise off.
# Three games at a time at the lowest priority, so anything else on saturn comes first.
T=$HOME/repos/chessbot-tools; R=$HOME/repos/chessbot; D=$T/sweep; mkdir -p $D
E="cmd=$R/.venv/bin/chess-uci args=\"--run $R/runs/mA/A2\" option.Generation=1 option.RootNoise=false nodes=${NODES:-400}"
play() { # tag srand variant-options
  mkdir -p $D/cwd-$1 && cd $D/cwd-$1 && eval "nice -n 19 $T/fastchess/fastchess \
    -engine $E name=$1 $3 \
    -engine $E name=base option.RootActions=32 \
    -rounds 100 -games 2 -concurrency 3 -startup-ms 120000 -srand $2 \
    -openings file=$R/bench/openings-4ply.epd format=epd order=random -log file=/dev/null" > $D/$1.raw 2>&1
  echo "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1)" >> $D/sweep.log
}
play cscale_0.3  4101 "option.RootActions=32 option.CScale=0.3"
play cscale_0.03 4102 "option.RootActions=32 option.CScale=0.03"
play cscale_1.0  4103 "option.RootActions=32 option.CScale=1.0"
play cvisit_200  4104 "option.RootActions=32 option.CVisit=200"
play cvisit_10   4105 "option.RootActions=32 option.CVisit=10"
play root_16     4106 "option.RootActions=16"
play root_64     4107 "option.RootActions=64"
echo SWEEP_DONE >> $D/sweep.log
