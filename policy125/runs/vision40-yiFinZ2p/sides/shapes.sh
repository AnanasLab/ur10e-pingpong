#!/bin/bash
set -eu
ids=""
for j in {0..7}; do
   bash run.sh geometry.py "$j" > "logs/geometry-$j.log" 2>&1 &
   ids="$ids $!"
done
rc=0
for n in $ids; do wait "$n" || rc=1;done
wc -l variant-*.jsonl
exit "$rc"
