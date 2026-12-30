#!/bin/bash
# The size study: one pass each, residual 6x96, 10x128, 15x192, then attention 10x256.
until grep -q PILOT_DONE ~/runs/n1/pilot.log; do sleep 20; done
~/train.sh res-6x96 res 6 96 2e-3
~/train.sh res-10x128 res 10 128 2e-3
~/train.sh res-15x192 res 15 192 2e-3
~/train.sh attn-10x256 attn 10 256 $(cat ~/attn_lr 2>/dev/null || echo 1e-3)
echo "$(date '+%F %T') N1_DONE" >> ~/runs/n1/n1.log
