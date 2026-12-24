#!/bin/bash
set -eu
mkdir -p holdout
trap 'touch holdout/FAILED' ERR
pids=""
for j in 24 28 32 36; do
 "$1" heldout.py "$j" 4 >"holdout/$j.log" &
 pids="$pids $!"
done
for p in $pids; do wait "$p"; done
touch holdout/FIN
