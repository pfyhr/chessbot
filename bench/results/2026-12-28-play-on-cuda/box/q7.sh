#!/bin/bash
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
. ~/box_lib.sh
E3=$HOME/engine3; E4=$HOME/engine4; TC=5+0.05
note() { echo "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1) | on time: $(grep -c 'on time' $D/$1.raw)" >> $D/matches.log; }
while pgrep -f "[f]astchess/fastchess" > /dev/null; do sleep 5; done
note clock_l128_vs_old
play_tc clock_l128_vs_lc0 20 5312 $TC "$(clocked $E3 new-l128 128)" "$(lc0_clocked)"
# The TensorRT path, the card to itself. The first run builds and stores its engines.
cd $E4 && for mode in "" "--overlap"; do
  .venv/bin/python bench/search_profile.py --run run --device cuda --nodes 51200 --searches puct --leaves 32,64,128,256,512 --inference tensorrt $mode 2>/dev/null | grep -E "^\{" > ~/prof/e4_trt$(echo $mode | tr -d " -")_51200.jsonl
done
.venv/bin/python bench/search_profile.py --run run --device cuda --nodes 51200 --searches puct --leaves 32,128 2>/dev/null | grep -E "^\{" > ~/prof/e4_graphs_51200.jsonl
echo "$(date '+%F %T') TRT_PROFILES_DONE" >> $D/matches.log
play_tc clock_trt128_vs_graphs128 30 5321 $TC "$(clocked $E4 trt-l128 128 option.Inference=tensorrt)" "$(clocked $E3 graphs-l128 128)"
play_tc clock_trt64_vs_graphs128 20 5322 $TC "$(clocked $E4 trt-l64 64 option.Inference=tensorrt)" "$(clocked $E3 graphs-l128 128)"
echo "$(date '+%F %T') CLOCK_DONE" >> $D/matches.log
C=6
ours4() { echo "-engine cmd=$E4/.venv/bin/python args=\"-m chessbot.uci --run $E/run\" name=A2-puct@$1-l$2$3 option.Generation=1 option.Search=puct option.Leaves=$2 $4 nodes=$1"; }
# TensorRT's numbers differ a little from PyTorch's: same search, same nodes, should be level.
play trt_vs_graphs_800 50 5401 $C "$(ours4 800 8 -trt option.Inference=tensorrt)" "$(ours4 800 8 -graphs)"
play 12800_vs_3200_l32 50 5104 $C "$(ours 12800 32)" "$(ours 3200 32)"
play 12800_vs_lc0_12800 50 5105 $C "$(ours 12800 32)" "$(lc0 12800)"
echo "$(date '+%F %T') Q7_DONE" >> $D/matches.log
