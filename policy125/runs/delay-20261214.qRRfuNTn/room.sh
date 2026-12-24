#!/bin/bash
set -eu
py="$1"
export PING_ROOM="${PING_ROOM:-$HOME/sorbonne-sim/results/ceiling-d405/room-next/clear}"
mkdir -p clear
trap 'touch clear/FAILED' ERR
run(){
  name=$1;shift
  "$py" exact.py clear/"$name" "$@" >clear/"$name".log
}
run target25 --save & a=$!
(run raw25 --mode old && run jitter --cam-jitter 25) & b=$!
run ordered --cam-jitter 25 --batch & c=$!
run orderedboth --cam-jitter 25 --cmd-jitter 8 --batch & d=$!
wait "$a"
touch clear/BASE
"$py" launch.py clear/start >clear/start.log & e=$!
wait "$c"
run target45 --mat 45 & f=$!
wait "$b"
wait "$d"
touch clear/MAIN
wait "$e"
wait "$f"
touch clear/FIN
