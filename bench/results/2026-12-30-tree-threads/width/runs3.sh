#!/bin/zsh
cd ${0:h}; D=r25600
run() { n=$1; k=$2; l=$3; o=$4; shift 4; [[ -f $D/$n.json ]] || env "$@" PYTHONPATH=$HOME/repos/chessbot-threads/python nice -n 5 ~/repos/chessbot-gate/.venv/bin/python arm2.py 25600 48 $k $l $o $D/$n.json 2>> runs.err; }
run ov-level-256-pc-drop level 256 1 AZ_PASS_COLL=1 AZ_DROP_PHANTOMS=1
run ov-level-128-pc-drop level 128 1 AZ_PASS_COLL=1 AZ_DROP_PHANTOMS=1
run ov-old-128-drop old 128 1 AZ_DROP_PHANTOMS=1
run ov-level-256-pc-div8-drop level 256 1 AZ_PASS_COLL=1 AZ_ALLOWED_DIV=8 AZ_DROP_PHANTOMS=1
echo RUNS3_DONE >> runs.err
