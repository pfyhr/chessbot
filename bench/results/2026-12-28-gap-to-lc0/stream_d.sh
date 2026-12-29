#!/bin/zsh
# Why our search stops gaining above 1600 nodes: is it the root budget split?
# Same 3200 nodes, 8 root candidates against 32.
source /private/tmp/claude-501/s/584383381768/scratchpad/curve/lib.sh
oursm() { print -r -- "-engine cmd=$W/snap-uci args=\"--run $R/runs/mA/A2\" name=A2@$1m$2 option.Generation=1 option.RootActions=$2 option.RootNoise=false option.Leaves=32 option.LeavesPerMove=16 nodes=$1"; }
play A2_3200_m8_vs_m32 50 3401 "$(oursm 3200 8)" "$(oursm 3200 32)"
play A2_3200_m4_vs_m32 50 3402 "$(oursm 3200 4)" "$(oursm 3200 32)"
