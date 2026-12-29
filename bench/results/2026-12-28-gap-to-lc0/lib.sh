# Shared by the three streams. Fixed-node matches only, one game at a time per stream.
D=/private/tmp/claude-501/s/584383381768/scratchpad/curve; W=/private/tmp/claude-501/s/584383381768/scratchpad/wide
R=$HOME/repos/chessbot; FC=$HOME/repos/fastchess/fastchess; NETS=$R/runs/lc0-ladder/nets
ours() { print -r -- "-engine cmd=$W/snap-uci args=\"--run $R/runs/mA/A2\" name=A2@$1 option.Generation=1 option.RootActions=32 option.RootNoise=false option.Leaves=32 option.LeavesPerMove=16 nodes=$1"; }
lc0() { print -r -- "-engine cmd=lc0 args=\"--weights=$NETS/$1.pb.gz\" name=$1@$2 option.Threads=1 nodes=$2"; }
play() { # tag rounds srand engine-a engine-b
  mkdir -p $D/cwd-$1 && cd $D/cwd-$1 && eval "nice -n 10 $FC $4 $5 -rounds $2 -games 2 -concurrency 1 -srand $3 \
    -openings file=$R/bench/openings-4ply.epd format=epd order=random -log file=/dev/null" > $D/$1.raw 2>&1
  print "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1) | on time: $(grep -c 'on time' $D/$1.raw)" >> $D/curve.log
}
