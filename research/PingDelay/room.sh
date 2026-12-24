#!/bin/bash
set -eu
py="$1"
export PING_ROOM="${PING_ROOM:-$HOME/sorbonne-sim/results/ceiling-d405/room-next/clear}"
base=${2:-clear}
if [ "$base" = color ]; then export PING_DETECTOR=chroma; else export PING_DETECTOR=brightness; fi
mkdir -p "$base"
trap 'touch $base/FAILED' ERR
run(){
  name=$1;shift
  "$py" exact.py $base/"$name" "$@" >$base/"$name".log
}
run target25 --save & a=$!
(run raw25 --mode old && run jitter --cam-jitter 25) & b=$!
(run ordered --cam-jitter 25 --batch && touch "$base/ORD") & c=$!
run orderedboth --cam-jitter 25 --cmd-jitter 8 --batch & d=$!
wait "$a"
touch $base/BASE
"$py" launch.py $base/start >$base/start.log & e=$!
wait "$c"
run target45 --mat 45 & f=$!
wait "$b"
wait "$d"
touch $base/MAIN
wait "$e"
wait "$f"
touch $base/FIN
