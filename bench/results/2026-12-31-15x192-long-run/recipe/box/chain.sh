#!/bin/bash
# The recipe test: three ways to spend the next 136M positions from the same main line.
#   std    2e-3 held for 109M, then a copy annealed over 27M   (the recipe as it was)
#   low    5e-4 held for 109M, then a copy annealed over 27M   (a lower rate)
#   long   a copy annealed from 2e-3 over all 136M             (a long anneal)
mkdir -p ~/runs/n4
until ls ~/data/val/*/game_off.npy > /dev/null 2>&1; do sleep 15; done
~/arm.sh std 2e-3 1231e6 0.0221
~/arm.sh low 5e-4 1231e6 0.0221
~/arm.sh long 2e-3 1123e6 0.1211
ok=1; for a in std low long; do tail -1 ~/runs/n4/$a/train.log | grep -q "stopped:" || ok=0; done
if [ $ok = 1 ]; then echo "$(date '+%F %T') N4_DONE" >> ~/runs/n4/n4.log; else echo "$(date '+%F %T') N4_FAILED" >> ~/runs/n4/n4.log; fi
