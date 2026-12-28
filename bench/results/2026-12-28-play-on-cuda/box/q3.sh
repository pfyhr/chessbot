#!/bin/bash
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
. ~/box_lib.sh
# What walking the tree while the card works costs at equal nodes: up to two calls' leaves in flight.
play overlap_vs_serial_25600_l256 50 5201 4 "$(ours2 25600 256 -overlap option.Overlap=true)" "$(ours2 25600 256)"
play overlap_vs_serial_6400_l64 50 5202 4 "$(ours2 6400 64 -overlap option.Overlap=true)" "$(ours2 6400 64)"
echo Q3_DONE >> ~/matches/matches.log
