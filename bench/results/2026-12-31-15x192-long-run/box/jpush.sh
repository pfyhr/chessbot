#!/bin/bash
# jupiter: standby push of shards to the rented box, used only if diskdatorn's push stops.
# Sends, in order, each shard of order-288.txt that the box neither holds nor has read, never
# more than CAP waiting. Copy I of N takes every Nth shard.   jpush.sh HOST PORT [CAP] [I] [N]
B=$HOME/repos/chessbot-n1/runs/n3-backup; cd $B; H=$1; P=$2; CAP=${3:-80}; I=${4:-0}; N=${5:-1}
K="ssh -p $P -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30 -o ConnectTimeout=20"
log() { echo "$(date "+%F %T") [$I/$N] $*" >> $B/push.log; }
onbox() { $K root@$H "[ -d data/store/$1 ] || cat data/stream-*/consumed-*.txt 2>/dev/null | grep -qx $1" < /dev/null; }
log "start to $H:$P, cap $CAP"
n=0; ln=-1
while read -r s; do
  ln=$((ln+1)); [ $((ln % N)) = $I ] || continue
  onbox $s && continue
  [ -d store/$s ] || { log "not here: $s"; continue; }
  while w=$($K root@$H 'ls data/store | wc -l' < /dev/null 2>/dev/null); [ "${w:-0}" -ge $CAP ]; do sleep 120; done
  ok=0
  for try in 1 2 3 4 5 6 7 8 9 10; do
    tar cf - -C store $s | $K root@$H "mkdir -p data/incoming-j && rm -rf data/incoming-j/$s && tar xf - -C data/incoming-j && { [ -d data/store/$s ] || mv data/incoming-j/$s data/store/$s; }" && { ok=1; break; }
    log "retry $s ($try)"; sleep 60
  done
  [ $ok = 1 ] || { log "PUSH_FAILED $s"; exit 1; }
  n=$((n+1)); log "sent $n: $s (${w:-?} waiting)"
done < order-288.txt
log "PUSH_DONE $n"
