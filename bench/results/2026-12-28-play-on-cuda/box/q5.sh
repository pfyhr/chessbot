#!/bin/bash
# Clock matches first, the card to themselves; then the fixed-node matches that were queued.
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
. ~/box_lib.sh
E3=$HOME/engine3
note() { echo "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1) | on time: $(grep -c 'on time' $D/$1.raw)" >> $D/matches.log; }
# The two fixed-node matches still running when the queue was reordered.
while pgrep -f "[f]astchess/fastchess" > /dev/null; do sleep 10; done
note l256_vs_l32_25600; note overlap_vs_serial_25600_l256

# Speed of the newest tree with nothing else on the card.
cd $E3 && for mode in "" "--overlap" "--overlap --compile"; do
  .venv/bin/python bench/search_profile.py --run run --device cuda --nodes 51200 --searches puct --leaves 32,64,128,256,384,512 $mode 2>/dev/null | grep -E "^\{" > ~/prof/e3_$(echo x$mode | tr -d " -")_51200.jsonl
done
.venv/bin/python bench/search_profile.py --run run --device cuda --nodes 51200 --searches gumbel,puct --leaves 32,128,256 --inference eager 2>/dev/null | grep -E "^\{" > ~/prof/e3_eager_51200.jsonl
echo "$(date '+%F %T') PROFILES_DONE" >> $D/matches.log

TC=5+0.05
play_tc clock_new_vs_old 30 5301 $TC "$(clocked $E3 new-l128-overlap 128 option.Overlap=true)" "$(clocked $E old-eager-l128 128 option.Inference=eager)"
# Which call width, and overlap or not, at a clock: five settings of the new path, all against all.
mkdir -p $D/cwd-widths && cd $D/cwd-widths && eval "$FC $(clocked $E3 l32 32) $(clocked $E3 l64-overlap 64 option.Overlap=true) $(clocked $E3 l128 128) $(clocked $E3 l128-overlap 128 option.Overlap=true) $(clocked $E3 l256-overlap 256 option.Overlap=true) \
  -each tc=$TC -rounds 6 -games 2 -concurrency 1 -srand 5303 -openings file=$E/bench/openings-4ply.epd format=epd order=random -log file=/dev/null" > $D/clock_widths.raw 2>&1
echo "$(date '+%F %T') clock_widths: done, $(grep -c 'Finished game' $D/clock_widths.raw) games, on time: $(grep -c 'on time' $D/clock_widths.raw)" >> $D/matches.log
play_tc clock_new_vs_lc0 20 5302 $TC "$(clocked $E3 new-l128-overlap 128 option.Overlap=true)" "$(lc0_clocked)"
echo "$(date '+%F %T') CLOCK_DONE" >> $D/matches.log

C=6
play 12800_vs_3200_l32 50 5104 $C "$(ours 12800 32)" "$(ours 3200 32)"
play 12800_vs_lc0_12800 50 5105 $C "$(ours 12800 32)" "$(lc0 12800)"
play l128_vs_l32_12800 50 5102 $C "$(ours 12800 128)" "$(ours 12800 32)"
echo "$(date '+%F %T') Q5_DONE" >> $D/matches.log
