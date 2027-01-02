#!/bin/bash
# The policy-head screening: the size study's recipe and data (374M positions), with what
# Lc0's training does differently on the policy side switched on one step at a time.
#   r15-conv            15x192, conv policy head
#   r10-conv            10x128, conv policy head
#   r10-conv-mask       10x128, conv head, policy loss over the legal moves only
#   r10-conv-mask-mix   the same with the value target 0.7 game result + 0.3 search value
# The large net goes first: it reads slowly enough for the push to stay ahead.
mkdir -p ~/runs/n5
until ls ~/data/val/*/game_off.npy > /dev/null 2>&1; do sleep 15; done
~/train.sh r15-conv 15 192 --policy-head conv
~/train.sh r10-conv 10 128 --policy-head conv
~/train.sh r10-conv-mask 10 128 --policy-head conv --mask-illegal
~/train.sh r10-conv-mask-mix 10 128 --policy-head conv --mask-illegal --value-mix 0.3
ok=1; for a in r15-conv r10-conv r10-conv-mask r10-conv-mask-mix; do tail -1 ~/runs/n5/$a/train.log | grep -q "stopped:" || ok=0; done
if [ $ok = 1 ]; then echo "$(date '+%F %T') N5_DONE" >> ~/runs/n5/n5.log; else echo "$(date '+%F %T') N5_FAILED" >> ~/runs/n5/n5.log; fi
