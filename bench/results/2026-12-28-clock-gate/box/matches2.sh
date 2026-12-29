#!/bin/bash
# After matches.sh: the cache at equal nodes (it should change nothing), the call width with Lc0's
# net at the clock, the tests that need a card, and the search profile with and without the cache.
E=$HOME/engine; FC=$HOME/fastchess/fastchess; D=$HOME/matches; mkdir -p $D
PY=$E/.venv/bin/python; BOOK=$E/bench/openings-8moves-4000.epd; TC=${TC:-5+0.05}
until grep -q MATCHES_DONE $D/matches.log 2>/dev/null; do sleep 10; done
lc0net() { echo "-engine cmd=$PY args=\"-m chessbot.uci --lc0-net $HOME/lc0net/net.onnx --device cuda\" name=$1 option.Search=puct $2"; }
a2() { echo "-engine cmd=$PY args=\"-m chessbot.uci --run $E/run --device cuda\" name=$1 option.Generation=1 option.Search=puct $2"; }
play() { # tag rounds seed engine-a engine-b limits
  mkdir -p $D/cwd-$1 && cd $D/cwd-$1 && eval "$FC $4 $5 $6 -rounds $2 -games 2 -concurrency 1 -srand $3 \
    -openings file=$BOOK format=epd order=random -log file=/dev/null" > $D/$1.raw 2>&1
  echo "$(date '+%F %T') $1: $(grep -E '^Elo:' $D/$1.raw | tail -1) | $(grep -E '^Games:' $D/$1.raw | tail -1) | on time: $(grep -c 'on time' $D/$1.raw)" >> $D/matches.log
  tail -1 $D/matches.log
}
# Equal nodes: the cache changes how fast a search is, not what it finds.
play nodes3200_cache_vs_none 100 9201 "$(a2 a2-cache 'option.Leaves=32 nodes=3200')" "$(a2 a2-none 'option.Leaves=32 option.NNCacheSize=0 nodes=3200')" ""
# The call width with Lc0's net in our engine, at the clock.
play clock_lc0net_l64_vs_l128 40 9202 "$(lc0net lc0net-l64 option.Leaves=64)" "$(lc0net lc0net-l128 option.Leaves=128)" "-each tc=$TC"
cd $E
echo "== tests" > ~/after.log
$PY -m pytest -q tests/test_play_forward.py tests/test_lc0_net.py tests/test_eval_cache.py 2>&1 | tail -4 >> ~/after.log
for NET in "--run run" "--lc0-net $HOME/lc0net/net.onnx"; do
  for CACHE in 0 1000000; do
    echo "== profile $NET cache $CACHE" >> ~/after.log
    $PY bench/search_profile.py $NET --device cuda --nodes 51200 --searches puct --leaves 32,64,128,256 --cache $CACHE 2>&1 | grep -E '^\{' >> ~/after.log
  done
done
echo "$(date '+%F %T') MATCHES2_DONE" >> $D/matches.log
