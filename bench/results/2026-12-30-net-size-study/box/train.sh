#!/bin/bash
# On the box: one pass over the store for one net.  train.sh NAME TRUNK BLOCKS CHANNELS LR [extra args]
# The same shard order and the same four sampler processes for every net; constant rate after a
# warm-up, with a copy split off and annealed at 85M, 170M and 340M positions.
E=$HOME/engine; PY=$E/.venv/bin/python; D=$HOME/data; NAME=$1; TRUNK=$2; BLOCKS=$3; CH=$4; LR=$5; shift 5
ST=$D/stream-$NAME; OUT=$HOME/runs/n1/$NAME; mkdir -p $ST $OUT
for s in $(cat ~/order.txt); do [ -e $ST/$s ] || ln -s $D/store/$s $ST/$s; done
# The pass gives about 345M positions (games are cut at the sampler's width) and the last copy
# anneals until 374M, so the first twelve shards are read a second time at the end.
for s in $(head -12 ~/order.txt); do [ -e $ST/again-$s ] || ln -s $D/store/$s $ST/again-$s; done
[ -s $ST/order.txt ] || { cat ~/order.txt; head -12 ~/order.txt | sed 's/^/again-/'; } > $ST/order.txt
cd $E && $PY -m chessbot.train_supervised --stream $ST --val $D/val --out $OUT --resume \
  --trunk $TRUNK --blocks $BLOCKS --channels $CH --batch ${BATCH:-4096} --lr $LR --schedule wsd --warmup ${WARMUP:-1000} \
  --branch-at ${BRANCH:-85e6,170e6,340e6} --workers 4 --bf16 --compile --eval-every ${EVERY:-1000} --save-every 5000 \
  --device cuda "$@" >> $OUT/train.log 2>&1
echo "$(date '+%F %T') TRAIN_DONE $NAME $(tail -1 $OUT/train.log | cut -c1-200)" >> $HOME/runs/n1/n1.log
