#!/bin/bash
set -eu
py="$1"
name="$2"
workers="$3"
mkdir -p "$name"
trap 'touch "$name/FAILED"' ERR
pids=""
for ((i=0;i<48;i+=48/workers)); do
  "$py" "$name.py" "$i" "$((48/workers))" >"$name/$i.log" &
  pids="$pids $!"
done
for p in $pids; do wait "$p"; done
touch "$name/FIN"
