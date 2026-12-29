#!/bin/zsh
# Our own net under PUCT against Lc0's 96x8 net in Lc0: with the search equal, what is left is the net.
# Starts when stream H's last match is in.
source /private/tmp/claude-501/s/584383381768/scratchpad/curve/lib.sh
Q=/private/tmp/claude-501/s/584383381768/scratchpad/puct
while ! grep -q 'A2_puct_3200_vs_puct_800:' $D/curve.log; do sleep 20; done
sleep 5
puctA() { print -r -- "-engine cmd=$Q/snap-uci args=\"--run $R/runs/mA/A2\" name=A2-puct@$1 option.Generation=1 option.Search=puct option.Leaves=$2 nodes=$1"; }
N=11258-96x8-se-5
play A2_puct_800_vs_lc0_800 50 3901 "$(puctA 800 8)" "$(lc0 $N 800)"
play A2_puct_800_vs_lc0_200 50 3902 "$(puctA 800 8)" "$(lc0 $N 200)"
play A2_puct_3200_vs_lc0_800 50 3903 "$(puctA 3200 32)" "$(lc0 $N 800)"
