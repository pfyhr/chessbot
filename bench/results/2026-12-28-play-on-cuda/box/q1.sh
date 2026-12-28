#!/bin/bash
. ~/box_lib.sh
C=6
# The new network call against the old one: same search, same nodes. Should be level.
play graphs_vs_eager_800 100 5101 $C "$(ours 800 8 -graphs)" "$(ours 800 8 -eager option.Inference=eager)"
# What a wide call costs when the budget is large: 1 % of the budget against 0.25 % and 0.125 %.
play l128_vs_l32_12800 50 5102 $C "$(ours 12800 128)" "$(ours 12800 32)"
play l256_vs_l32_25600 50 5103 $C "$(ours 25600 256)" "$(ours 25600 32)"
# The gain per doubling above 6400 nodes.
play 12800_vs_3200_l32 50 5104 $C "$(ours 12800 32)" "$(ours 3200 32)"
# The network gap at a larger budget, equal nodes.
play 12800_vs_lc0_12800 50 5105 $C "$(ours 12800 32)" "$(lc0 12800)"
play 51200_vs_12800_l32 50 5106 $C "$(ours 51200 32)" "$(ours 12800 32)"
echo Q1_DONE >> ~/matches/matches.log
