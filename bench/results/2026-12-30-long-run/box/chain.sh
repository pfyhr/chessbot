#!/bin/bash
# The long run: residual 10x128, one pass over about 1.6 billion positions, the first 345M of
# them the size study's in the same order. Waits for the validation shard, which downloads
# beside the others.
mkdir -p ~/runs/n2
until ls ~/data/val/*/game_off.npy > /dev/null 2>&1; do sleep 15; done
~/train.sh res-10x128 res 10 128 2e-3
if tail -1 ~/runs/n2/res-10x128/train.log | grep -q "stopped:"; then echo "$(date '+%F %T') N2_DONE" >> ~/runs/n2/n2.log
else echo "$(date '+%F %T') N2_FAILED" >> ~/runs/n2/n2.log; fi
