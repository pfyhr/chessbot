#!/bin/bash
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
. ~/box_lib.sh
E4=$HOME/engine4; TC=5+0.05
until grep -q Q7_DONE $D/matches.log; do sleep 10; done
# Which width for the TensorRT path at this clock: three settings, all against all.
mkdir -p $D/cwd-trtwidths && cd $D/cwd-trtwidths && eval "$FC $(clocked $E4 trt-l32 32 option.Inference=tensorrt) $(clocked $E4 trt-l64 64 option.Inference=tensorrt) $(clocked $E4 trt-l128 128 option.Inference=tensorrt) \
  -each tc=$TC -rounds 10 -games 2 -concurrency 1 -srand 5331 -openings file=$E/bench/openings-4ply.epd format=epd order=random -log file=/dev/null" > $D/clock_trt_widths.raw 2>&1
echo "$(date '+%F %T') clock_trt_widths: done, $(grep -c 'Finished game' $D/clock_trt_widths.raw) games, on time: $(grep -c 'on time' $D/clock_trt_widths.raw)" >> $D/matches.log
echo "$(date '+%F %T') Q8_DONE" >> $D/matches.log
