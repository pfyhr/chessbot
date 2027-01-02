#!/bin/bash
# diskdatorn: start three copies of push5.sh and their guard.   start3.sh HOST PORT [CAP] [BW]
cd /mnt/st3raid/chessbot || exit 1
[ -d lc0-store ] || exit 1
pgrep -f "push5.s[h]" > /dev/null && { echo "already running"; exit 0; }
for i in 0 1 2; do nohup ./push5.sh $1 $2 ${4:-6000} ${3:-200} $i 3 > push5-$i.out 2>&1 < /dev/null & done
nohup ./guard5.sh > guard5.out 2>&1 < /dev/null &
sleep 2; echo "started $(pgrep -f 'push5.s[h]' | wc -l)"
