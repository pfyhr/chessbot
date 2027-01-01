#!/bin/bash
# diskdatorn: send the validation shard, then the shards of order-n4.txt in order, to a
# rented box, BW kB/s at most, and never more than CAP shards waiting unread on the box. A
# shard lands in data/incoming and is moved into data/store whole, so training never opens
# half of one. Several copies run side by side, copy I of N taking every Nth shard, because
# one stream to a far box is slow.   push4.sh HOST PORT [BW] [CAP] [I] [N]
D=/mnt/st3raid/chessbot; cd $D; H=$1; P=$2; BW=${3:-12000}; CAP=${4:-80}; I=${5:-0}; N=${6:-1}
K="ssh -p $P -i $HOME/.ssh/chessbot_box -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30 -o ConnectTimeout=20"
log() { echo "$(date "+%F %T") [$I/$N] $*" >> $D/push4.log; }
send() { # source-dir name target-dir
  for try in 1 2 3 4 5 6 7 8 9 10; do
    nice rsync -a --bwlimit=$BW -e "$K" $1/$2 root@$H:data/incoming/ < /dev/null && $K root@$H "rm -rf data/$3/$2 && mv data/incoming/$2 data/$3/$2" < /dev/null && return 0
    log "retry $2 ($try)"; sleep 60
  done; return 1
}
touch pushed4.txt; log "start to $H:$P, $BW kB/s, cap $CAP ($(wc -l < pushed4.txt) sent before)"
V=training-run1-test80-20250819-2017
if [ $I = 0 ] && ! grep -qx $V pushed4.txt; then
  if send lc0-val $V val; then echo $V >> pushed4.txt; log "sent val"; else log "PUSH_FAILED val"; exit 1; fi
fi
n=0; ln=-1
while read -r s; do
  ln=$((ln+1)); [ $((ln % N)) = $I ] || continue
  grep -qx $s pushed4.txt && continue
  while w=$($K root@$H 'ls data/store | wc -l' < /dev/null 2>/dev/null); [ "${w:-0}" -ge $CAP ]; do sleep 120; done
  t0=$(date +%s)
  if send lc0-store $s store; then
    echo $s >> pushed4.txt; n=$((n+1))
    if [ $n -le 5 ] || [ $((n % 10)) = 0 ]; then log "sent $n (last one $(( $(date +%s) - t0 )) s, $(du -sm lc0-store/$s | cut -f1) MB, ${w:-?} waiting)"; fi
  else log "PUSH_FAILED $s"; exit 1; fi
done < order-n4.txt
log "PUSH_DONE $n"
