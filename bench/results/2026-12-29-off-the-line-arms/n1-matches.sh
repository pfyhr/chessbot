#!/bin/zsh
# After N1 (run.sh): does the arm trained on positions next to the games play better?
#  1. the arm against the control arm (N0, mix 0) head to head, 800 nodes each, 200 games, with the
#     gauntlet's engine, book and settings (PUCT, 8 leaves a call);
#  2. the arm, then the control, against four pool members at 800 nodes (bench/gauntlet.sh rate).
# One game at a time: warm-A2's rating plays two, and mercury stays at six engine processes.
S=/private/tmp/claude-501/s/584383381768/scratchpad; R=$HOME/repos/chessbot; C=$HOME/repos/chessbot-clock
PY=$HOME/repos/chessbot-page/.venv/bin/python; FC=$HOME/repos/fastchess/fastchess
BOOK=$C/bench/openings-8moves-4000.epd; L=$S/n1/after.log; N=$R/runs/n0/n0.log
until grep -q "N1_DONE\|offline arm FAILED\|offline shard FAILED" $N; do sleep 60; done
grep -q N1_DONE $N || { print "$(date '+%F %T') N1 failed, nothing played" >> $L; exit 1 }
E=$S/n1/engine; mkdir -p $E/cwd
if [[ ! -x $E/uci ]]; then
  cp -R $C/python $E/python
  print -r -- "#!/bin/zsh" > $E/uci
  print -r -- "PYTHONPATH=$E/python exec $PY -m chessbot.uci \"\$@\"" >> $E/uci
  chmod +x $E/uci
fi
print "$(date '+%F %T') engine $(git -C $C describe --always --dirty)" >> $L
if ! grep -q "^Games: 200," $S/n1/match.raw 2>/dev/null; then
  ( cd $E/cwd && nice -n 10 $FC \
      -engine cmd=$E/uci "args=--run $R/runs/n0/offline" option.Generation=1 option.Search=puct option.Leaves=8 nodes=800 name=offline \
      -engine cmd=$E/uci "args=--run $R/runs/n0/mix0.0" option.Generation=1 option.Search=puct option.Leaves=8 nodes=800 name=control \
      -rounds 100 -games 2 -concurrency 1 -srand 7301 \
      -openings file=$BOOK format=epd order=random -log file=/dev/null ) > $S/n1/match.raw 2>&1
fi
print "$(date '+%F %T') offline against control at 800: $(grep -E '^(Games|Elo|Ptnml)' $S/n1/match.raw | tail -3 | tr '\n' ' ')" >> $L
print "$(date '+%F %T') faults: $(grep -ciE 'disconnect|illegal move|stall|loses on time' $S/n1/match.raw)" >> $L
cd $C
export NETS=$R/runs/lc0-ladder/nets PY CONC=1 GAMES=100
export AGAINST="lc0-96x8@200 lc0-96x8@800 sf19@1000 sf19@4000"
for arm in offline mix0.0; do
  bench/gauntlet.sh rate $R/runs/n0/$arm 1 800 > $S/n1/rate-$arm.txt 2>&1
  print "$(date '+%F %T') $arm@800: $(tail -1 $S/n1/rate-$arm.txt)" >> $L
done
print "$(date '+%F %T') AFTER_DONE" >> $L
