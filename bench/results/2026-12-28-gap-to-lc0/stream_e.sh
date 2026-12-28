#!/bin/zsh
# Same network in both searches: Lc0's 96x8 net in our search against Lc0 itself.
# Waits for stream C to finish so that at most six engines run at once.
source /private/tmp/claude-501/s/584383381768/scratchpad/curve/lib.sh
P=/private/tmp/claude-501/s/584383381768/scratchpad/probe
while pgrep -f stream_c.sh >/dev/null; do sleep 30; done
oursL() { print -r -- "-engine cmd=$P/snap-uci args=\"--lc0-net $P/96x8.onnx\" name=ours-96x8@$1 option.RootActions=32 option.RootNoise=false option.Leaves=32 option.LeavesPerMove=16 nodes=$1"; }
N=11258-96x8-se-5
play sameNet_800_vs_lc0_800 50 3501 "$(oursL 800)" "$(lc0 $N 800)"
play sameNet_800_vs_lc0_200 50 3502 "$(oursL 800)" "$(lc0 $N 200)"
play sameNet_3200_vs_lc0_800 50 3503 "$(oursL 3200)" "$(lc0 $N 800)"
play sameNet_3200_vs_800 50 3504 "$(oursL 3200)" "$(oursL 800)"
