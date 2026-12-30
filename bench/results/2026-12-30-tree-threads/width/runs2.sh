#!/bin/zsh
cd ${0:h}; D=r25600
run() { n=$1; k=$2; l=$3; o=$4; shift 4; [[ -f $D/$n.json ]] || env "$@" PYTHONPATH=$HOME/repos/chessbot-threads/python nice -n 5 ~/repos/chessbot-gate/.venv/bin/python arm2.py 25600 48 $k $l $o $D/$n.json 2>> runs.err; }
run p-old-128-check old 128 0 X=1
run ov-old-128 old 128 1 X=1
run ov-old-256 old 256 1 X=1
run ov-old-256-div16 old 256 1 AZ_ALLOWED_DIV=16
run ov-old-256-div16-drop old 256 1 AZ_ALLOWED_DIV=16 AZ_DROP_PHANTOMS=1
run ov-old-256-drop old 256 1 AZ_DROP_PHANTOMS=1
run ov-level-256-pc level 256 1 AZ_PASS_COLL=1
run ov-level-256-pc-div16 level 256 1 AZ_PASS_COLL=1 AZ_ALLOWED_DIV=16
run ov-level-256-pc-div16-drop level 256 1 AZ_PASS_COLL=1 AZ_ALLOWED_DIV=16 AZ_DROP_PHANTOMS=1
run ov-level-256-pc-div32-drop level 256 1 AZ_PASS_COLL=1 AZ_ALLOWED_DIV=32 AZ_DROP_PHANTOMS=1
run ov-level-128-pc-div16-drop level 128 1 AZ_PASS_COLL=1 AZ_ALLOWED_DIV=16 AZ_DROP_PHANTOMS=1
run ov-old-128-div16-drop old 128 1 AZ_ALLOWED_DIV=16 AZ_DROP_PHANTOMS=1
run p-old-128-div16 old 128 0 AZ_ALLOWED_DIV=16
run p-old-128-div64 old 128 0 AZ_ALLOWED_DIV=64
echo RUNS2_DONE >> runs.err
