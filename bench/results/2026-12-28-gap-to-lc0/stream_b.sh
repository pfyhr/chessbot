#!/bin/zsh
# Lc0's Elo per doubling of nodes, with a net the size of ours (96x8).
source /private/tmp/claude-501/s/584383381768/scratchpad/curve/lib.sh
N=11258-96x8-se-5
play lc0_256_vs_128 100 3201 "$(lc0 $N 256)" "$(lc0 $N 128)"
play lc0_512_vs_256 100 3202 "$(lc0 $N 512)" "$(lc0 $N 256)"
play lc0_1024_vs_512 100 3203 "$(lc0 $N 1024)" "$(lc0 $N 512)"
play lc0_2048_vs_1024 50 3204 "$(lc0 $N 2048)" "$(lc0 $N 1024)"
play lc0_4096_vs_2048 50 3205 "$(lc0 $N 4096)" "$(lc0 $N 2048)"
