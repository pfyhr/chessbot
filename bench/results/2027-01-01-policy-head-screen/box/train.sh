#!/bin/bash
# On the box: one pass over the shards of ~/order.txt for one net, 340M positions and a copy
# annealed over the next 34M.   train.sh NAME BLOCKS CHANNELS [trainer options]
E=$HOME/engine; PY=$E/.venv/bin/python; D=$HOME/data; NAME=$1; BLOCKS=$2; CH=$3; shift 3
ST=$D/stream-$NAME; OUT=$HOME/runs/n5/$NAME; mkdir -p $ST $OUT
for s in $(cat ~/order.txt); do [ -e $ST/$s ] || ln -s $D/store/$s $ST/$s; done
[ -s $ST/order.txt ] || cp ~/order.txt $ST/order.txt
cd $E && $PY -m chessbot.train_supervised --stream $ST --val $D/val --out $OUT --resume \
  --trunk res --blocks $BLOCKS --channels $CH --batch 4096 --lr 2e-3 --schedule wsd --warmup 1000 \
  --branch-at 340e6 --workers 6 --bf16 --compile --eval-every 2000 --save-every 5000 \
  --device cuda "$@" >> $OUT/train.log 2>&1
echo "$(date '+%F %T') ARM_DONE $NAME $(tail -1 $OUT/train.log | cut -c1-200)" >> $HOME/runs/n5/n5.log
