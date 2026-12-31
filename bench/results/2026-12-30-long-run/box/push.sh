#!/bin/bash
# diskdatorn: send the validation shard, then the shards of order-288.txt in order, to a
# rented box, 25 MB/s at most. A shard lands in data/incoming and is moved into data/store
# whole, so training never opens half of one.   push.sh HOST PORT
D=/mnt/st3raid/chessbot; cd $D; H=$1; P=$2
K="ssh -p $P -i $HOME/.ssh/chessbot_box -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30"
log() { echo "$(date "+%F %T") $*" >> $D/push.log; }
send() { # source-dir name target-dir
  for try in 1 2 3 4 5 6; do
    nice rsync -a --bwlimit=25000 -e "$K" $1/$2 root@$H:data/incoming/ < /dev/null && $K root@$H "rm -rf data/$3/$2 && mv data/incoming/$2 data/$3/$2" < /dev/null && return 0
    log "retry $2 ($try)"; sleep 30
  done; return 1
}
touch pushed.txt; log "start to $H:$P ($(wc -l < pushed.txt) sent before)"
V=training-run1-test80-20250819-2017
if ! grep -qx $V pushed.txt; then
  if send lc0-val $V val; then echo $V >> pushed.txt; log "sent val"; else log "PUSH_FAILED val"; exit 1; fi
fi
n=0
while read -r s; do
  grep -qx $s pushed.txt && continue
  if send lc0-store $s store; then
    echo $s >> pushed.txt; n=$((n+1))
    if [ $((n % 10)) = 0 ]; then log "sent $n"; fi
  else log "PUSH_FAILED $s"; exit 1; fi
done < order-288.txt
log "PUSH_DONE $n"
