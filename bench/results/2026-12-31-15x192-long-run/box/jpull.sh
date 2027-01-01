#!/bin/bash
# jupiter: copy from diskdatorn (LAN) the shards of order-288.txt that it has not yet sent to
# the box, last one first (diskdatorn sends from the front), so jupiter can take the push over.   jpull.sh
B=$HOME/repos/chessbot-n1/runs/n3-backup; cd $B; mkdir -p store part
DD=pontus@192.168.50.142; R=/mnt/st3raid/chessbot
log() { echo "$(date "+%F %T") $*" >> $B/pull.log; }
log "start"
n=0
while read -r s; do
  [ -d store/$s ] && continue
  ssh -o BatchMode=yes $DD "grep -qx $s $R/pushed3.txt" < /dev/null && continue
  rm -rf part/$s
  if ssh -o BatchMode=yes $DD "tar cf - -C $R/lc0-store $s" < /dev/null | tar xf - -C part && [ -d part/$s ]; then
    mv part/$s store/$s; n=$((n+1)); [ $((n % 10)) = 0 ] && log "have $n"
  else log "failed $s"; sleep 20; fi
done < <(tail -r order-288.txt)
log "PULL_DONE $n new, $(ls store | wc -l | tr -d ' ') here"
