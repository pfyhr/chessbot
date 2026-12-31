#!/bin/bash
# On the box after the matches: where a search's time goes, phase by phase, at the settings played.
cd ~/engine
echo "== tests"
.venv/bin/python -m pytest -q tests/test_tree_threads.py tests/test_collisions.py tests/test_keep_tree.py tests/test_uci_clock.py tests/test_play_forward.py tests/test_lc0_net.py tests/test_eval_cache.py 2>&1 | tail -6
P=".venv/bin/python bench/search_profile.py --lc0-net $HOME/lc0net/net.onnx --device cuda --inference tensorrt --searches puct --nodes 51200 --cache 1000000 --phases"
run() { echo "== $*"; $P "$@" 2>&1 | grep -E '^\{|Error|error' ; }
run --leaves 128,256
run --leaves 128,256 --tree-threads 3
run --leaves 128,256 --overlap
run --leaves 128,256 --overlap --tree-threads 3
run --leaves 256 --overlap --tree-threads 3 --collisions 12
run --leaves 256 --overlap --tree-threads 4 --collisions 12
echo PROFILE_DONE
