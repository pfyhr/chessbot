#!/bin/bash
# On the box after rent_bench.sh's `engine` part: fastchess, then the speed of each net.
E=$HOME/engine; PY=$E/.venv/bin/python
[ -x ~/fastchess/fastchess ] || { git clone -q --depth 1 https://github.com/Disservin/fastchess ~/fastchess && make -C ~/fastchess -j 8 > ~/fastchess-build.log 2>&1; }
~/fastchess/fastchess --version
cd $E
for N in r6 r10 r15; do
  echo "== speed: $N, 128 leaves"
  $PY bench/uci_speed.py --movetime 1000 --option Generation=1 --option Search=puct --option Leaves=128 -- $PY -m chessbot.uci --run $HOME/nets/$N --device cuda
done
for N in r10 r15; do
  echo "== speed: $N, 256 leaves"
  $PY bench/uci_speed.py --movetime 1000 --option Generation=1 --option Search=puct --option Leaves=256 -- $PY -m chessbot.uci --run $HOME/nets/$N --device cuda
done
echo SETUP_DONE
