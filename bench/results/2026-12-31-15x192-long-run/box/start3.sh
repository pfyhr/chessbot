#!/bin/bash
# diskdatorn: start three copies of push3.sh and their guard.   start3.sh HOST PORT [CAP] [BW]
cd /mnt/st3raid/chessbot || exit 1
[ -d lc0-store ] || exit 1
pgrep -f "push3.s[h]" > /dev/null && { echo "already running"; exit 0; }
for i in 0 1 2; do nohup ./push3.sh $1 $2 ${4:-6000} ${3:-140} $i 3 > push3-$i.out 2>&1 < /dev/null & done
nohup ./guard3.sh > guard3.out 2>&1 < /dev/null &
sleep 2; echo "started $(pgrep -f 'push3.s[h]' | wc -l)"
