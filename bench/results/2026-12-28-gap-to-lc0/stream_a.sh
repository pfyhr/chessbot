#!/bin/zsh
# Our Elo per doubling of nodes above 512 (warm-A2, wide batches).
source /private/tmp/claude-501/s/584383381768/scratchpad/curve/lib.sh
play A2_1600_vs_800 100 3101 "$(ours 1600)" "$(ours 800)"
play A2_3200_vs_1600 100 3102 "$(ours 3200)" "$(ours 1600)"
