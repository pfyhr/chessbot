#!/bin/bash
# The same matches with the engines sharing the card through MPS.
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
. ~/box_lib.sh
C=${C:-6}
play graphs_vs_eager_800 50 5101 $C "$(ours 800 8 -graphs)" "$(ours 800 8 -eager option.Inference=eager)"
play l256_vs_l32_25600 50 5103 $C "$(ours 25600 256)" "$(ours 25600 32)"
play 12800_vs_3200_l32 50 5104 $C "$(ours 12800 32)" "$(ours 3200 32)"
play l128_vs_l32_12800 50 5102 $C "$(ours 12800 128)" "$(ours 12800 32)"
play 12800_vs_lc0_12800 50 5105 $C "$(ours 12800 32)" "$(lc0 12800)"
echo Q2_DONE >> ~/matches/matches.log
