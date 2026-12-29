#!/bin/bash
# pause.sh stop|cont: hold the matches while a timing run has the card to itself.
if [ "$1" = stop ]; then pkill -STOP -f "[f]astchess/fastchess"; pkill -STOP -f "[c]hessbot.uci"; pkill -STOP -f "[l]c0/build/release"
else pkill -CONT -f "[c]hessbot.uci"; pkill -CONT -f "[l]c0/build/release"; pkill -CONT -f "[f]astchess/fastchess"; fi
true
