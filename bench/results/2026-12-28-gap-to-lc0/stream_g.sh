#!/bin/zsh
# PUCT in our search, with Lc0's 96x8 net: against Lc0 itself and against our Gumbel search.
# Takes over stream E's slot once E's first match is in: the remaining E matches are replayed here, later.
source /private/tmp/claude-501/s/584383381768/scratchpad/curve/lib.sh
P=/private/tmp/claude-501/s/584383381768/scratchpad/probe; Q=/private/tmp/claude-501/s/584383381768/scratchpad/puct
while ! grep -q 'sameNet_800_vs_lc0_800:' $D/curve.log; do sleep 20; done
pkill -f curve/stream_e.sh; sleep 1
pkill -f "cwd-sameNet_800_vs_lc0_200" ; pkill -f "name=ours-96x8@800 .*name=11258-96x8-se-5@200"; sleep 5
gumbelL() { print -r -- "-engine cmd=$Q/snap-uci args=\"--lc0-net $P/96x8.onnx\" name=gumbel-96x8@$1 option.RootActions=32 option.RootNoise=false option.Leaves=32 option.LeavesPerMove=16 nodes=$1"; }
puctL() { print -r -- "-engine cmd=$Q/snap-uci args=\"--lc0-net $P/96x8.onnx\" name=puct-96x8@$1 option.Search=puct option.Leaves=$2 nodes=$1"; }
N=11258-96x8-se-5
play sameNet_puct_800_vs_lc0_800 50 3701 "$(puctL 800 8)" "$(lc0 $N 800)"
play sameNet_puct_800_vs_gumbel_800 50 3702 "$(puctL 800 8)" "$(gumbelL 800)"
play sameNet_puct_3200_vs_lc0_3200 50 3703 "$(puctL 3200 32)" "$(lc0 $N 3200)"
play sameNet_gumbel_800_vs_lc0_200 50 3502 "$(gumbelL 800)" "$(lc0 $N 200)"
