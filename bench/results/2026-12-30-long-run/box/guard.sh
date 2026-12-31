#!/bin/bash
# diskdatorn: end a push rsync that runs longer than 180 s (a shard takes about 25 s);
# push.sh then retries it. Stops when push.sh (pid $1) is gone.
cd /mnt/st3raid/chessbot
while kill -0 $1 2>/dev/null; do
  for p in $(pgrep -f "rsync -a --bwlimit=25000 -e ssh -p"); do
    e=$(ps -o etimes= -p $p | tr -d ' ')
    if [ "${e:-0}" -gt 180 ]; then kill $p; echo "$(date '+%F %T') guard ended rsync $p after $e s" >> push.log; fi
  done
  sleep 20
done
