#!/bin/bash
# On the box: "waiting missing done" = shards waiting unread, shards of the order neither here
# nor read yet, and 1 once training has ended.
cd ~/data; c=$(cat stream-*/consumed-*.txt 2>/dev/null | sort -u)
m=0; for s in $(cat ~/order.txt); do [ -d store/$s ] || echo "$c" | grep -qx $s || m=$((m+1)); done
d=0; grep -q "N3_DONE\|N3_FAILED" ~/runs/n3/n3.log 2>/dev/null && d=1
echo "$(ls store | wc -l) $m $d"
