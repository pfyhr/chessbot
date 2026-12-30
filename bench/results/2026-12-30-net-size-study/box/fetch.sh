#!/bin/zsh
# mercury: copy the size study's finished checkpoints and logs off the box as they appear.
SSH=(ssh -p 36534 -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=30 root@180.189.55.43)
L=$HOME/repos/chessbot/runs/n1; mkdir -p $L
while :; do
  $SSH[@] 'cd ~/runs/n1 && for f in n1.log pilot.log */log.jsonl */train.log [ar]*/branch_*.pt; do [ -f $f ] && echo "$(stat -c %s $f) $f"; done; true' 2>/dev/null > $L/.remote || { sleep 120; continue; }
  while read -r size f; do
    case $f in *.pt) [ -f $L/$f ] && [ $(stat -f %z $L/$f) = $size ] && continue ;; esac
    mkdir -p $L/${f:h}
    $SSH[@] "cat ~/runs/n1/$f" < /dev/null > $L/$f.part 2>/dev/null && [ $(stat -f %z $L/$f.part) -ge $size ] && mv $L/$f.part $L/$f
    case $f in *.pt) print "$(date '+%F %T') fetched $f ($size bytes)" >> $L/fetch.log ;; esac
  done < $L/.remote
  grep -q N1_DONE $L/n1.log 2>/dev/null && [ $(grep -c '\.pt$' $L/.remote) = $(ls $L/*/branch_*.pt 2>/dev/null | wc -l) ] && { print "$(date '+%F %T') FETCH_DONE" >> $L/fetch.log; break; }
  sleep 600
done
