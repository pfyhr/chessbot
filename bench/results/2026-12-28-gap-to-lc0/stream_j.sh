#!/bin/zsh
# PUCT at equal nodes with wider network calls: does filling a call cost strength per node?
# Starts when stream H's last match is in.
source /private/tmp/claude-501/s/584383381768/scratchpad/curve/lib.sh
Q=/private/tmp/claude-501/s/584383381768/scratchpad/puct
while ! grep -q 'A2_puct_3200_vs_puct_800:' $D/curve.log; do sleep 20; done
sleep 12
puctW() { print -r -- "-engine cmd=$Q/snap-uci args=\"--run $R/runs/mA/A2\" name=A2-puct@$1-l$2 option.Generation=1 option.Search=puct option.Leaves=$2 nodes=$1"; }
play A2_puct_800_l32_vs_l8 50 4001 "$(puctW 800 32)" "$(puctW 800 8)"
play A2_puct_3200_l128_vs_l32 50 4002 "$(puctW 3200 128)" "$(puctW 3200 32)"
play A2_puct_3200_l256_vs_l32 50 4003 "$(puctW 3200 256)" "$(puctW 3200 32)"
