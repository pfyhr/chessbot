#!/bin/bash
# What Lc0 gets from its width: its speed at one thread and narrower calls, and a clock match of
# Lc0 at its defaults against Lc0 with one search thread and 128 positions a call.
E=$HOME/engine; PY=$E/.venv/bin/python; LC0=$HOME/lc0/build/release/lc0; W=$HOME/lc0net/net.pb.gz
FC=$HOME/fastchess/fastchess; D=$HOME/matches; BOOK=$E/bench/openings-8moves-4000.epd
cd $E
speed() { echo "== speed: $1"; shift; $PY bench/uci_speed.py --movetime ${MT:-3000} "$@"; }
for MT in 150 3000; do export MT; echo "==== movetime $MT"
  speed "Lc0 defaults" -- $LC0 --weights=$W
  speed "Lc0 threads 1, minibatch 128" --option Threads=1 --option MinibatchSize=128 -- $LC0 --weights=$W
  speed "Lc0 threads 1, minibatch 256" --option Threads=1 --option MinibatchSize=256 -- $LC0 --weights=$W
  speed "Lc0 threads 2, minibatch 128" --option Threads=2 --option MinibatchSize=128 -- $LC0 --weights=$W
  speed "Lc0 threads 2, minibatch 64" --option Threads=2 --option MinibatchSize=64 -- $LC0 --weights=$W
done
echo SPEED_DONE
mkdir -p $D/cwd-lc0w && cd $D/cwd-lc0w && $FC -engine cmd=$LC0 args="--weights=$W" name=lc0-default \
  -engine cmd=$LC0 args="--weights=$W --threads=1 --minibatch-size=128" name=lc0-t1-mb128 \
  -each tc=5+0.05 -rounds 100 -games 2 -concurrency 1 -srand 9301 \
  -openings file=$BOOK format=epd order=random -log file=/dev/null > $D/pair_lc0w.raw 2>&1
echo "$(date '+%F %T') pair_lc0w (default against threads 1, minibatch 128): $(grep -E '^Elo:' $D/pair_lc0w.raw | tail -1) | $(grep -E '^Games:' $D/pair_lc0w.raw | tail -1)" >> $D/matches.log
echo "$(date '+%F %T') LC0W_DONE" >> $D/matches.log
