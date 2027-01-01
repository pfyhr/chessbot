#!/bin/bash
# The 15x192 run: residual 15x192, one pass over the 288 shards the 10x128 long run read, in
# the same order, with the same recipe and the same three marks.
mkdir -p ~/runs/n3
until ls ~/data/val/*/game_off.npy > /dev/null 2>&1; do sleep 15; done
~/train.sh res-15x192 res 15 192 2e-3
if tail -1 ~/runs/n3/res-15x192/train.log | grep -q "stopped:"; then echo "$(date '+%F %T') N3_DONE" >> ~/runs/n3/n3.log
else echo "$(date '+%F %T') N3_FAILED" >> ~/runs/n3/n3.log; fi
