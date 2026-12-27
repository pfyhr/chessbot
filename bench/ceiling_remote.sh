#!/bin/bash
# Runs on the rented box: Lc0 with its own nets against Stockfish 19, one game at
# a time, same clock for both. Started by bench/ceiling_check.sh; see that file.
# Results: ~/ceiling/out/summary.log (one line per pairing), *.raw, *.pgn.
set -u
cd ~/ceiling && mkdir -p out
FC=~/fastchess/fastchess; LC0=~/lc0/build/release/lc0; SF=~/Stockfish/src/stockfish
BOOK=~/ceiling/UHO_Lichess_4852_v1.epd
# "All cores" leaves two logical cores for Lc0's own search threads.
SFALL=$(( $(nproc) - 2 ))

pair () {  # tag net sf-threads sf-hash-MB tc rounds
  local tag=$1 net=$2 threads=$3 hash=$4 tc=$5 rounds=$6
  [ -e out/$tag.done ] && return
  $FC -engine cmd=$LC0 name=lc0-$net args="--weights=$HOME/ceiling/nets/$net.pb.gz --backend=cuda-auto --preload" option.MoveOverheadMs=30 \
      -engine cmd=$SF name=sf19-t$threads option.Threads=$threads option.Hash=$hash \
      -each tc=$tc -rounds $rounds -games 2 -concurrency 1 -srand 2712 \
      -openings file=$BOOK format=epd order=random \
      -draw movenumber=40 movecount=8 score=8 -resign movecount=4 score=800 twosided=true \
      -recover -pgnout file=out/$tag.pgn -log file=/dev/null > out/$tag.raw 2>&1
  echo "$(date '+%F %T') $tag: $(grep -E '^Elo:' out/$tag.raw | tail -1) | $(grep -E '^Games:' out/$tag.raw | tail -1) | on time: $(grep -c 'on time' out/$tag.raw)" >> out/summary.log
  touch out/$tag.done
}

R=${ROUNDS:-50}
# Largest net first: it answers whether the goal is reachable at all.
for net in bt4 t3-512 t1-256; do
  pair ${net}_all_10 $net $SFALL 2048 10+0.1 $R
  pair ${net}_t1_10  $net 1      256  10+0.1 $R
done
# The longer clock, for whichever net did best against all cores.
best=$(for net in bt4 t3-512 t1-256; do
         echo "$(grep -E '^Games:' out/${net}_all_10.raw | tail -1 | sed -E 's/.*Points: ([0-9.]+).*/\1/') $net"
       done | sort -rn | head -1 | cut -d' ' -f2)
pair ${best}_all_60 $best $SFALL 2048 60+0.6 ${LONGROUNDS:-30}
echo "ALLDONE $(date '+%F %T')" >> out/summary.log
