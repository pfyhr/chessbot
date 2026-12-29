#!/bin/zsh
# Anchors: how many Lc0 nodes (96x8 net) our 800 and 3200 nodes are worth.
source /private/tmp/claude-501/s/584383381768/scratchpad/curve/lib.sh
N=11258-96x8-se-5
for M in 16 32 64 128; do play A2_800_vs_lc0_$M 50 33$M "$(ours 800)" "$(lc0 $N $M)"; done
for M in 64 128 256; do play A2_3200_vs_lc0_$M 50 34$M "$(ours 3200)" "$(lc0 $N $M)"; done
