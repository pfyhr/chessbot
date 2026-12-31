#!/bin/zsh
# arms one after another; each line: NAME KIND LEAVES [ENV=VALUE ...]
cd ${0:h}; D=r25600; mkdir -p $D
run() { n=$1; k=$2; l=$3; shift 3; [[ -f $D/$n.json ]] || env "$@" PYTHONPATH=$HOME/repos/chessbot-threads/python nice -n 5 ~/repos/chessbot-gate/.venv/bin/python arm.py 25600 48 $k $l $D/$n.json 2>> runs.err; }
run ref old 8 X=1
run old-128 old 128 X=1
run old-256 old 256 X=1
run old-512 old 512 X=1
run level-128 level 128 X=1
run level-256 level 256 X=1
run level-512 level 512 X=1
run level-256-passcoll level 256 AZ_PASS_COLL=1
run level-256-cap32 level 256 AZ_PASS_CAP=32
run level-256-drop level 256 AZ_DROP_PHANTOMS=1
run old-256-drop old 256 AZ_DROP_PHANTOMS=1
run old-512-drop old 512 AZ_DROP_PHANTOMS=1
run old-256-div16 old 256 AZ_ALLOWED_DIV=16
run old-512-div16 old 512 AZ_ALLOWED_DIV=16
run level-512-passcoll level 512 AZ_PASS_COLL=1
run level-128-passcoll level 128 AZ_PASS_COLL=1
run level-256-passcoll-div16 level 256 AZ_PASS_COLL=1 AZ_ALLOWED_DIV=16
run level-512-drop level 512 AZ_DROP_PHANTOMS=1
echo RUNS_DONE >> runs.err
