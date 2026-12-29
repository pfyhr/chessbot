#!/bin/zsh
# mercury, 2026-12-29: what the moves of three arms cost by Stockfish's count (bench/move_loss.py).
# The control, the teacher's off-line arm and the own-search arm, at 0, 200 and 800 nodes, on
# 2,000 game positions and the 2,000 positions one random move after them.
S=/private/tmp/claude-501/s/584383381768/scratchpad; R=$HOME/repos/chessbot
PY=$HOME/repos/chessbot-page/.venv/bin/python; B=$HOME/repos/chessbot-gate/bench; N=$R/runs/n0
PYTHONPATH=$S/n2/snap/python nice -n 10 $PY $B/move_loss.py $R/runs/lc0-data/store-val \
  control=$N/mix0.0/gen1.pt offline=$N/offline/gen1.pt self50=$N/self50/gen1.pt \
  --count ${COUNT:-2000} --nodes 0 200 800 --cache $S/ml/sf-cache.json --workers 1 > $S/ml/move_loss-${COUNT:-2000}.txt 2>&1
print "ML_DONE $(date '+%F %T')" >> $S/ml/move_loss-${COUNT:-2000}.txt
