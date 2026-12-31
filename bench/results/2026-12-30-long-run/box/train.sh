#!/bin/bash
# On the box: one pass over the shards of ~/order.txt for one net.  train.sh NAME TRUNK BLOCKS CHANNELS LR
# Constant rate after a warm-up, with a copy split off and annealed at each mark of BRANCH.
E=$HOME/engine; PY=$E/.venv/bin/python; D=$HOME/data; NAME=$1; TRUNK=$2; BLOCKS=$3; CH=$4; LR=$5; shift 5
ST=$D/stream-$NAME; OUT=$HOME/runs/n2/$NAME; mkdir -p $ST $OUT
for s in $(cat ~/order.txt); do [ -e $ST/$s ] || ln -s $D/store/$s $ST/$s; done
[ -s $ST/order.txt ] || cp ~/order.txt $ST/order.txt
cd $E && $PY -m chessbot.train_supervised --stream $ST --val $D/val --out $OUT --resume \
  --trunk $TRUNK --blocks $BLOCKS --channels $CH --batch ${BATCH:-4096} --lr $LR --schedule wsd --warmup ${WARMUP:-1000} \
  --branch-at ${BRANCH:-340e6,680e6,1360e6} --workers ${WORKERS:-4} --bf16 --compile --eval-every ${EVERY:-2000} --save-every 5000 \
  --device cuda "$@" >> $OUT/train.log 2>&1
echo "$(date '+%F %T') TRAIN_DONE $NAME $(tail -1 $OUT/train.log | cut -c1-200)" >> $HOME/runs/n2/n2.log
