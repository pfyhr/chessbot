#!/bin/bash
# On the box: one arm of the recipe test. Continues the 15x192 main line (~/resume.pt, 1122M
# positions at a constant 2e-3) over the shards of ~/order.txt.   arm.sh NAME LR MARK FRAC
# The main line runs at LR until MARK positions, then a copy anneals to 0 over FRAC * MARK.
E=$HOME/engine; PY=$E/.venv/bin/python; D=$HOME/data; NAME=$1; LR=$2; MARK=$3; FRAC=$4
ST=$D/stream-$NAME; OUT=$HOME/runs/n4/$NAME; mkdir -p $ST $OUT
[ -s $OUT/resume.pt ] || cp ~/resume.pt $OUT/resume.pt
for s in $(cat ~/order.txt); do [ -e $ST/$s ] || ln -s $D/store/$s $ST/$s; done
[ -s $ST/order.txt ] || cp ~/order.txt $ST/order.txt
cd $E && $PY -m chessbot.train_supervised --stream $ST --val $D/val --out $OUT --resume \
  --trunk res --blocks 15 --channels 192 --batch 4096 --lr $LR --schedule wsd --warmup 1000 \
  --branch-at $MARK --branch-frac $FRAC --workers 6 --bf16 --compile --eval-every 2000 --save-every 5000 \
  --device cuda >> $OUT/train.log 2>&1
echo "$(date '+%F %T') ARM_DONE $NAME $(tail -1 $OUT/train.log | cut -c1-200)" >> $HOME/runs/n4/n4.log
