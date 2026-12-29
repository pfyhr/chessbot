# Fixed-node matches on the rented box (bash). Sourced by the match scripts.
E=$HOME/engine; FC=$HOME/fastchess/fastchess; D=$HOME/matches; mkdir -p $D
PY=$E/.venv/bin/python
# ours NODES LEAVES [NAME-SUFFIX] [EXTRA OPTIONS]: our net under PUCT.
ours() { echo "-engine cmd=$PY args=\"-m chessbot.uci --run $E/run\" name=A2-puct@$1-l$2$3 option.Generation=1 option.Search=puct option.Leaves=$2 $4 nodes=$1"; }
# lc0 NODES: Lc0 0.32.1 with its 96x8 net, one search thread.
lc0() { echo "-engine cmd=$HOME/lc0/build/release/lc0 args=\"--weights=$HOME/lc0net/net.pb.gz\" name=lc0-96x8@$1 option.Threads=1 nodes=$1"; }
# play TAG ROUNDS SRAND CONCURRENCY ENGINE-A ENGINE-B
play() {
  mkdir -p $D/cwd-$1 && cd $D/cwd-$1 && eval "$FC $5 $6 -rounds $2 -games 2 -concurrency $4 -srand $3 \
    -openings file=$E/bench/openings-4ply.epd format=epd order=random -log file=/dev/null" > $D/$1.raw 2>&1
  echo "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1) | on time: $(grep -c 'on time' $D/$1.raw)" >> $D/matches.log
  tail -1 $D/matches.log
}
# ours2 NODES LEAVES [NAME-SUFFIX] [EXTRA OPTIONS]: the newer tree (~/engine2), fixed nodes.
E2=$HOME/engine2
ours2() { echo "-engine cmd=$E2/.venv/bin/python args=\"-m chessbot.uci --run $E/run\" name=A2-puct@$1-l$2$3 option.Generation=1 option.Search=puct option.Leaves=$2 $4 nodes=$1"; }
# clocked TREE NAME LEAVES [EXTRA OPTIONS]: our net at a clock (set by play_tc).
clocked() { echo "-engine cmd=$1/.venv/bin/python args=\"-m chessbot.uci --run $E/run\" name=$2 option.Generation=1 option.Search=puct option.Leaves=$3 $4"; }
lc0_clocked() { echo "-engine cmd=$HOME/lc0/build/release/lc0 args=\"--weights=$HOME/lc0net/net.pb.gz\" name=lc0-96x8"; }
# play_tc TAG ROUNDS SRAND TC ENGINE-A ENGINE-B: one game at a time, the card to themselves.
play_tc() {
  mkdir -p $D/cwd-$1 && cd $D/cwd-$1 && eval "$FC $5 $6 -each tc=$4 -rounds $2 -games 2 -concurrency 1 -srand $3 \
    -openings file=$E/bench/openings-4ply.epd format=epd order=random -log file=/dev/null" > $D/$1.raw 2>&1
  echo "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1) | on time: $(grep -c 'on time' $D/$1.raw)" >> $D/matches.log
  tail -1 $D/matches.log
}
