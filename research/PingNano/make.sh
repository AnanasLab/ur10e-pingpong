#!/bin/bash
set -eu
trap 'touch DATERROR' ERR
mkdir -p logs
for j in 0 1 2 3; do
    "$1" generate.py "$j" > "logs/$j.log" &
    ids="${ids:-} $!"
done
for id in $ids; do wait "$id"; done
touch READY
