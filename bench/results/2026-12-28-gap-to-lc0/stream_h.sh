#!/bin/zsh
# PUCT against our Gumbel search with our own net (warm-A2), equal nodes.
# Takes over stream D's slot once its first match (8 root candidates) is in; the 4-candidate match is dropped.
source /private/tmp/claude-501/s/584383381768/scratchpad/curve/lib.sh
Q=/private/tmp/claude-501/s/584383381768/scratchpad/puct
while ! grep -q 'A2_3200_m8_vs_m32:' $D/curve.log; do sleep 20; done
pkill -f curve/stream_d.sh; sleep 1
pkill -f "name=A2@3200m4 "; sleep 5
gumbelA() { print -r -- "-engine cmd=$Q/snap-uci args=\"--run $R/runs/mA/A2\" name=A2-gumbel@$1 option.Generation=1 option.RootActions=32 option.RootNoise=false option.Leaves=32 option.LeavesPerMove=16 nodes=$1"; }
puctA() { print -r -- "-engine cmd=$Q/snap-uci args=\"--run $R/runs/mA/A2\" name=A2-puct@$1 option.Generation=1 option.Search=puct option.Leaves=$2 nodes=$1"; }
play A2_puct_800_vs_gumbel_800 50 3801 "$(puctA 800 8)" "$(gumbelA 800)"
play A2_puct_3200_vs_gumbel_3200 50 3802 "$(puctA 3200 32)" "$(gumbelA 3200)"
play A2_puct_3200_vs_puct_800 50 3803 "$(puctA 3200 32)" "$(puctA 800 8)"
