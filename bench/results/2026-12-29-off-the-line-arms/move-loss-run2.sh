#!/bin/zsh
# mercury: bench/move_loss.py on 4,000 positions a set at 0, 200 and 800 nodes, with the cache of
# Stockfish's values and the nets' picks.  run2.sh TAG NAME=CHECKPOINT [NAME=CHECKPOINT ...]
S=/private/tmp/claude-501/s/584383381768/scratchpad; R=$HOME/repos/chessbot
PY=$HOME/repos/chessbot-page/.venv/bin/python; B=$HOME/repos/chessbot-lc0fast/bench
TAG=$1; shift
PYTHONPATH=$S/n2/snap/python nice -n 10 $PY $B/move_loss.py $R/runs/lc0-data/store-val "$@" \
  --count 4000 --nodes 0 200 800 --cache $S/ml/sf-cache.json --workers 1 > $S/ml/move_loss-$TAG.txt 2>&1
print "ML_DONE $(date '+%F %T')" >> $S/ml/move_loss-$TAG.txt
