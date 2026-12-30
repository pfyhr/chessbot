#!/bin/bash
# On the box: the 88 test80 tars of our store, straight from Lc0's storage, converted to shards
# as they land (16 connections), and the validation tar. Ends with DATA_DONE in ~/data/data.log.
E=$HOME/engine; PY=$E/.venv/bin/python; D=$HOME/data; mkdir -p $D/tars $D/store $D/val
BASE=https://storage.lczero.org/files/training_data/test80
one() { # name out-dir
  [ -e $2/$1/game_off.npy ] && return 0
  curl -s --retry 8 --retry-delay 10 -o $D/tars/$1.tar $BASE/$1.tar || { echo "$(date +%T) FAILED download $1"; return 1; }
  (cd $E && $PY -m chessbot.lc0_data $D/tars/$1.tar --out $2 --workers 1) > $D/tars/$1.log 2>&1 || { echo "$(date +%T) FAILED convert $1"; return 1; }
  rm -f $D/tars/$1.tar; echo "$(date +%T) $1 $(tail -1 $D/tars/$1.log)"
}
export -f one; export E PY D BASE
{ echo "$(date +%T) start"
  one training-run1-test80-20250819-2017 $D/val &
  xargs -P ${CONN:-15} -I{} bash -c 'one {} $D/store' < ~/order.txt
  wait
  echo "$(date +%T) shards: $(ls $D/store | wc -l) of $(wc -l < ~/order.txt), $(du -sh $D/store | cut -f1)"
  echo DATA_DONE; } >> $D/data.log 2>&1
