#!/bin/zsh
# How narrow a call has to be before width stops costing: 1 % of the budget against 0.25 %, then 2 % against 1 %.
source /private/tmp/claude-501/s/584383381768/scratchpad/curve/lib.sh
Q=/private/tmp/claude-501/s/584383381768/scratchpad/puct
puctA() { print -r -- "-engine cmd=$Q/snap-uci args=\"--run $R/runs/mA/A2\" name=A2-puct@$1$3 option.Generation=1 option.Search=puct option.Leaves=$2 $4 nodes=$1"; }
play A2_puct_3200_l32_vs_l8 50 4201 "$(puctA 3200 32 -l32)" "$(puctA 3200 8 -l8)"
play A2_puct_800_l16_vs_l8 50 4202 "$(puctA 800 16 -l16)" "$(puctA 800 8 -l8)"
