#!/bin/bash
# diskdatorn: end a push rsync that runs longer than 900 s (a shard takes about a minute);
# push3.sh then retries it. Stops when no push3.sh is running.
cd /mnt/st3raid/chessbot
sleep 30
while pgrep -f "push3.s[h]" > /dev/null; do
  for p in $(pgrep -f "rsync -a --bwlimit=[0-9]* -e ssh -p"); do
    e=$(ps -o etimes= -p $p | tr -d ' ')
    if [ "${e:-0}" -gt 900 ]; then kill $p; echo "$(date '+%F %T') guard ended rsync $p after $e s" >> push3.log; fi
  done
  sleep 20
done
