#!/bin/bash
set -eu
py="$1"
export PING_DETECTOR=chroma
export PING_ROOM="${PING_ROOM:-$HOME/sorbonne-sim/results/ceiling-d405/room-next/clear}"
mkdir -p sweep
trap 'touch sweep/FAILED' ERR
pids=""
for start in 0 12 24 36; do
  "$py" randomized.py sweep random "$start" 12 >"sweep/random$start.log" &
  pids="$pids $!"
done
for p in $pids; do wait "$p"; done
touch sweep/random.complete
pids=""
for start in 0 12 24 36; do
  "$py" randomized.py sweep fixed "$start" 12 >"sweep/fixed$start.log" &
  pids="$pids $!"
done
for p in $pids; do wait "$p"; done
touch sweep/FIN
