#!/bin/bash
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
. ~/box_lib.sh
E3=$HOME/engine3
# TensorRT against the graphs, the card to itself.
cd $E3 && .venv/bin/python bench/trt_trial.py --run run > ~/prof/trt_trial.jsonl 2> ~/trt.err
echo "$(date '+%F %T') TRT_DONE" >> $D/matches.log
# The clock matches again with the setting the round robin picked: 128 leaves, no overlap.
TC=5+0.05
play_tc clock_l128_vs_old 30 5311 $TC "$(clocked $E3 new-l128 128)" "$(clocked $E old-eager-l128 128 option.Inference=eager)"
play_tc clock_l128_vs_lc0 20 5312 $TC "$(clocked $E3 new-l128 128)" "$(lc0_clocked)"
echo "$(date '+%F %T') CLOCK_DONE" >> $D/matches.log
C=6
play 12800_vs_3200_l32 50 5104 $C "$(ours 12800 32)" "$(ours 3200 32)"
play 12800_vs_lc0_12800 50 5105 $C "$(ours 12800 32)" "$(lc0 12800)"
echo "$(date '+%F %T') Q6_DONE" >> $D/matches.log
