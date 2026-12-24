#!/bin/bash
set -eu
mkdir -p rays
trap 'touch rays/FAILED' ERR
pids=""
for j in 0 6 12 18; do
 "$1" render.py "$j" 6 >"rays/$j.log" &
 pids="$pids $!"
done
for p in $pids; do wait "$p"; done
touch rays/FIN
