#!/bin/zsh
# jupiter: two of our nets head to head at fixed nodes with the gauntlet's engine, book and
# settings (PUCT, 8 leaves a call).  jmatch.sh A B SEED [ROUNDS] [NODES] [CONC]
# A and B are folders under ~/repos/chessbot-n1/runs/n0/ holding gen1.pt.
export PATH=/opt/homebrew/bin:$HOME/.cargo/bin:$PATH
T=$HOME/repos/chessbot-n1; G=$HOME/repos/chessbot-gauntlet; PY=$HOME/repos/chessbot/.venv/bin/python
A=$1; B=$2; SEED=$3; ROUNDS=${4:-100}; NODES=${5:-800}; CONC=${6:-4}
M=$T/runs/matches; mkdir -p $M/cwd-$A-$B
if [[ ! -x $M/uci ]]; then
  print -r -- "#!/bin/zsh" > $M/uci
  print -r -- "PYTHONPATH=$G/python exec $PY -m chessbot.uci \"\$@\"" >> $M/uci
  chmod +x $M/uci
fi
RAW=$M/$A-vs-$B-s$SEED.raw
( cd $M/cwd-$A-$B && nice -n 5 $HOME/repos/fastchess/fastchess \
    -engine cmd=$M/uci "args=--run $T/runs/n0/$A --device cpu" option.Generation=1 option.Search=puct option.Leaves=8 nodes=$NODES name=$A \
    -engine cmd=$M/uci "args=--run $T/runs/n0/$B --device cpu" option.Generation=1 option.Search=puct option.Leaves=8 nodes=$NODES name=$B \
    -rounds $ROUNDS -games 2 -concurrency $CONC -srand $SEED \
    -openings file=$G/bench/openings-8moves-4000.epd format=epd order=random -log file=/dev/null ) > $RAW 2>&1
print "$(date '+%F %T') $A against $B at $NODES, seed $SEED: $(grep -E '^(Games|Elo)' $RAW | tail -2 | tr '\n' ' '); faults $(grep -ciE 'disconnect|illegal move|stall|loses on time' $RAW)" >> $T/runs/j.log
