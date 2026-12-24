#!/bin/bash
set -eu
py="$1"
export PING_DETECTOR=chroma
export PING_ROOM="${PING_ROOM:-$HOME/sorbonne-sim/results/ceiling-d405/room-next/clear}"
mkdir -p diagnosis
trap 'touch diagnosis/FAILED' ERR
pids=""
for name in camera_only command_only ideal_y; do
    "$py" diagnose.py "$name" >"diagnosis/$name.log" &
    pids="$pids $!"
done
for p in $pids; do wait "$p"; done
touch diagnosis/FIN
