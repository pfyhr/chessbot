#!/bin/zsh
# the fixed build at its defaults: overlap at narrower calls
cd ${0:h}; D=r25600
run() { n=$1; k=$2; l=$3; o=$4; shift 4; [[ -f $D/$n.json ]] || env "$@" PYTHONPATH=$HOME/repos/chessbot-threads/python nice -n 5 ~/repos/chessbot-gate/.venv/bin/python arm2.py 25600 48 $k $l $o $D/$n.json 2>> runs.err; }
run fix-old-128 old 128 0 X=1
run fix-ov-old-128 old 128 1 X=1
run fix-ov-old-64 old 64 1 X=1
run fix-ov-old-96 old 96 1 X=1
run fix-old-64 old 64 0 X=1
run fix-old-96 old 96 0 X=1
run fix-ov-old-48 old 48 1 X=1
echo RUNS4_DONE >> runs.err
