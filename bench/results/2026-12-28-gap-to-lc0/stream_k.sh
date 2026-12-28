#!/bin/zsh
# PUCT with our net: one more doubling of nodes, then two of Lc0's constants, which were tuned for Lc0's nets.
source /private/tmp/claude-501/s/584383381768/scratchpad/curve/lib.sh
Q=/private/tmp/claude-501/s/584383381768/scratchpad/puct
puctA() { print -r -- "-engine cmd=$Q/snap-uci args=\"--run $R/runs/mA/A2\" name=A2-puct@$1$3 option.Generation=1 option.Search=puct option.Leaves=$2 $4 nodes=$1"; }
play A2_puct_6400_vs_3200 50 4101 "$(puctA 6400 32)" "$(puctA 3200 32)"
play A2_puct_800_ptemp1_vs_default 50 4102 "$(puctA 800 8 -pt1.0 option.PolicyTemperature=1.0)" "$(puctA 800 8)"
play A2_puct_800_cpuct2.5_vs_default 50 4103 "$(puctA 800 8 -c2.5 option.CPuct=2.5)" "$(puctA 800 8)"
