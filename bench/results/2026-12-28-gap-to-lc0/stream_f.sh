#!/bin/zsh
# Does our search gain from more nodes when the network is a good one?
# Lc0's 96x8 net in our search, each doubling from 800 to 3200 nodes.
source /private/tmp/claude-501/s/584383381768/scratchpad/curve/lib.sh
P=/private/tmp/claude-501/s/584383381768/scratchpad/probe
oursL() { print -r -- "-engine cmd=$P/snap-uci args=\"--lc0-net $P/96x8.onnx\" name=ours-96x8@$1 option.RootActions=32 option.RootNoise=false option.Leaves=32 option.LeavesPerMove=16 nodes=$1"; }
play sameNet_1600_vs_800 50 3601 "$(oursL 1600)" "$(oursL 800)"
play sameNet_3200_vs_1600 50 3602 "$(oursL 3200)" "$(oursL 1600)"
