#!/bin/bash
set -eu
py="$1"
trap 'echo failed > FAILED' ERR
run(){
  out=$1;shift
  "$py" exact.py "$out" "$@" >"$out.log"
}
run target25 --save & a=$!
run target45 --mat 45 & b=$!
(run raw25 --mode old && run raw45 --mode old --mat 45 && touch BASELINES && run jitter --cam-jitter 25) & c=$!
("$py" launch.py start >start.log && touch LAUNCH) & d=$!
run ordered --cam-jitter 25 --batch & e=$!
wait "$a"
wait "$b"
touch EXACT
run both --cam-jitter 25 --cmd-jitter 8 & f=$!
run orderedboth --cam-jitter 25 --cmd-jitter 8 --batch & g=$!
wait "$c"
wait "$e"
touch COMPARE
run skew --cmd 78 & h=$!
run shifted --cmd 78 --estimate 78 --batch & i=$!
wait "$d"
wait "$f"
wait "$g"
wait "$h"
wait "$i"
touch ALLDONE
