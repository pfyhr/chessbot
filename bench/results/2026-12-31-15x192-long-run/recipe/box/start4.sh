#!/bin/bash
# diskdatorn: start three copies of push4.sh and their guard.   start3.sh HOST PORT [CAP] [BW]
cd /mnt/st3raid/chessbot || exit 1
[ -d lc0-store ] || exit 1
pgrep -f "push4.s[h]" > /dev/null && { echo "already running"; exit 0; }
for i in 0 1 2; do nohup ./push4.sh $1 $2 ${4:-6000} ${3:-200} $i 3 > push4-$i.out 2>&1 < /dev/null & done
nohup ./guard4.sh > guard4.out 2>&1 < /dev/null &
sleep 2; echo "started $(pgrep -f 'push4.s[h]' | wc -l)"
