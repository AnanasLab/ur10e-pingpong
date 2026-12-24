#!/bin/bash
set -eu
mkdir -p contrast_rays
trap 'touch contrast_rays/FAILED' ERR
pids=""
for j in 0 6 12 18; do
 "$1" remeasure.py "$j" 6 >"contrast_rays/$j.log" &
 pids="$pids $!"
done
for p in $pids; do wait "$p"; done
touch contrast_rays/FIN
