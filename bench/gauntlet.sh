#!/bin/zsh
# One rating for a net: fixed nodes against a frozen pool of opponents, one fit over all of it.
#
#   bench/gauntlet.sh pool                           round robin among the pool; once for a pool
#   bench/gauntlet.sh rate <run-dir> <gen> [nodes]   the net against every member, then its rating
#
# The pool is Lc0's 96x8 net and Stockfish 19, each at four fixed node counts a factor of four
# apart, on one thread. Ratings are Elo with lc0-96x8@800 at zero (bench/gauntlet_fit.py), so a
# net's number reads as its distance from Lc0's net of our size at 800 nodes. Our engine plays PUCT with narrow network calls
# (LEAVES, default 8), because the width of a call changes the strength at equal nodes.
#
# Nothing here depends on the clock, so games may run side by side (CONC) and on any machine. What
# has to stay the same is in bench/gauntlet/pool.versions: `rate` refuses to run against a pool
# played with another Stockfish, Lc0, net file or book.
#
# Every net meets a member over the same openings (the seed belongs to the member). A pairing that
# is already in the results file is not played again, so an interrupted run picks up where it was.
# The engine is copied to the output folder first, so the worktree may change while games run.
#
# Environment: GAMES a pairing (100), CONC (2), LEAVES (8), OPTS (more engine options,
# `option.Name=value ...`), AGAINST (the members a net meets, default all of them; one that is far
# stronger or weaker tells little), TAG, PY, FC, NETS, BOOK, OUT, GAUNTLET_DIR (where the
# results are kept, bench/gauntlet), CHESSBOT_ENGINES (a folder holding `lc0` and `stockfish`,
# ~/repos/chessbot-engines/bin: our own copies, taken before the ones on PATH).
setopt err_exit no_unset pipe_fail
ENGINES=${CHESSBOT_ENGINES:-$HOME/repos/chessbot-engines/bin}
[[ -d $ENGINES ]] && path=($ENGINES $path)
ROOT=${0:A:h:h}
G=${GAUNTLET_DIR:-$ROOT/bench/gauntlet}
PY=${PY:-python3}
FC=${FC:-$HOME/repos/fastchess/fastchess}
NETS=${NETS:-$ROOT/runs/lc0-ladder/nets}
BOOK=${BOOK:-$ROOT/bench/openings-8moves-4000.epd}
CONC=${CONC:-2}
LEAVES=${LEAVES:-8}
OPTS=${OPTS:-}
NET=$NETS/11258-96x8-se-5.pb.gz

LC0="cmd=lc0 args=\"--weights=$NET\" option.Threads=1"
SF="cmd=stockfish option.Threads=1 option.Hash=16"
POOL=(lc0-96x8@50 lc0-96x8@200 lc0-96x8@800 lc0-96x8@3200 sf19@250 sf19@1000 sf19@4000 sf19@16000)
typeset -A SPEC
for n in 50 200 800 3200; do SPEC[lc0-96x8@$n]="$LC0 nodes=$n"; done
for n in 250 1000 4000 16000; do SPEC[sf19@$n]="$SF nodes=$n"; done

die() { print -u2 -- "gauntlet: $*"; exit 1 }

versions() {
  print "stockfish: $(print uci | stockfish | grep '^id name' | head -1)"
  print "lc0: $(print uci | lc0 2>/dev/null | grep '^id name' | head -1)"
  print "net: $(shasum -a 256 < $NET | cut -d' ' -f1) ${NET:t}"
  print "book: $(shasum -a 256 < $BOOK | cut -d' ' -f1) ${BOOK:t}"
}

play() { # a b games seed results-file: one pairing, appended as "a b wins draws losses"
  local a=$1 b=$2 n=$3 raw=$OUT/raw/$1__$2.raw line w d l faults
  grep -q "^$a	$b	" $5 2>/dev/null && return 0
  ( cd $OUT/cwd && eval "nice -n 10 $FC -engine ${SPEC[$a]} name=$a -engine ${SPEC[$b]} name=$b \
      -rounds $(( n / 2 )) -games 2 -concurrency $CONC -srand $4 \
      -openings file=$BOOK format=epd order=random -log file=/dev/null" ) > $raw 2>&1 || true
  line=$(grep -E '^Games:' $raw | tail -1) || die "$a against $b gave no result, see $raw"
  [[ $line =~ 'Games: ([0-9]+), Wins: ([0-9]+), Losses: ([0-9]+), Draws: ([0-9]+)' ]] \
    || die "cannot read the result of $a against $b in $raw"
  (( match[1] == n )) || die "$a against $b stopped at ${match[1]} of $n games, see $raw"
  w=$match[2] l=$match[3] d=$match[4]
  faults=$(grep -ciE 'disconnect|illegal move|stall|loses on time' $raw || true)
  (( faults == 0 )) || print "# $a against $b: $faults lines of faults in the log" >> $5
  print "$a\t$b\t$w\t$d\t$l" >> $5
  print "$(date '+%F %T') $a against $b: +$w =$d -$l"
}

prepare() { # the output folder, and the engine as it is now
  mkdir -p $OUT/raw $OUT/cwd $G/runs
  [[ -f $BOOK ]] || die "no book at $BOOK"
  [[ -f $NET ]] || die "no Lc0 net at $NET (set NETS)"
}

case ${1:-} in
pool)
  GAMES=${GAMES:-100}
  OUT=${OUT:-$ROOT/runs/gauntlet/pool}
  prepare
  versions > $OUT/versions
  if [[ -s $G/pool.tsv ]]; then
    diff -q $OUT/versions $G/pool.versions > /dev/null \
      || die "bench/gauntlet/pool.tsv was played with other versions; move it away to start a new pool"
  else
    cp $OUT/versions $G/pool.versions
    print "# Round robin among the pool, $GAMES games a pairing: a b wins draws losses (for a)." > $G/pool.tsv
  fi
  k=0
  for (( i = 1; i <= $#POOL; i++ )); do
    for (( j = i + 1; j <= $#POOL; j++ )); do
      play $POOL[i] $POOL[j] $GAMES $(( 6100 + k++ )) $G/pool.tsv
    done
  done
  $PY $ROOT/bench/gauntlet_fit.py pool $G/pool.tsv | tee $G/pool.ratings
  ;;
rate)
  (( $# >= 3 )) || die "rate needs a run folder and a generation"
  RUN=${2:A}; GEN=$3; NODES=${4:-800}
  GAMES=${GAMES:-100}
  TAG=${TAG:-${RUN:t}-g$GEN@$NODES}
  OUT=${OUT:-$ROOT/runs/gauntlet/$TAG}
  prepare
  [[ -s $G/pool.tsv ]] || die "no pool yet: run bench/gauntlet.sh pool first"
  versions > $OUT/versions
  diff $OUT/versions $G/pool.versions || die "the pool was played with other versions (above)"
  if [[ ! -x $OUT/uci ]]; then
    cp -R $ROOT/python $OUT/engine
    print -r -- "#!/bin/zsh" > $OUT/uci
    print -r -- "PYTHONPATH=$OUT/engine exec $PY -m chessbot.uci \"\$@\"" >> $OUT/uci
    chmod +x $OUT/uci
  fi
  SPEC[$TAG]="cmd=$OUT/uci args=\"--run $RUN\" option.Generation=$GEN option.Search=puct option.Leaves=$LEAVES $OPTS nodes=$NODES"
  T=$G/runs/$TAG.tsv
  [[ -s $T ]] || print "# $TAG: ${RUN:t} generation $GEN, $NODES nodes, PUCT, $LEAVES leaves a call${OPTS:+, $OPTS}; engine $(git -C $ROOT describe --always --dirty)" > $T
  k=0
  for opp in $POOL; do
    (( ++k ))
    [[ -z ${AGAINST:-} || " $AGAINST " == *" $opp "* ]] || continue
    play $TAG $opp $GAMES $(( 7100 + k )) $T
  done
  $PY $ROOT/bench/gauntlet_fit.py rate $G/pool.tsv $T | tee $OUT/rating.txt
  print "$(date +%F)\t$TAG\t$(tail -1 $OUT/rating.txt)" >> $G/ratings.tsv
  ;;
*)
  die "usage: gauntlet.sh pool | gauntlet.sh rate <run-dir> <gen> [nodes]"
  ;;
esac
