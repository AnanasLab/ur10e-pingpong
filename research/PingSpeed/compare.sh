#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p cache
export PING_VENDOR=${PING_VENDOR:-"$(cd ../PingNano/vendor && pwd)"}
name=$(mktemp -d "$PWD/repeat.XXXXXXXX")
echo "$name"
sha256sum -c best.sha256
cp -r common *.py run.sh gpu.sh best.pt modes.jsonl calibration.csv "$name"
cd "$name"
mkdir -p cache data
for setup in 'none physics 1,2,4,6,8,12,16,24 64 3 physics' 'full render 1,2,4,6,8,12 64 3 render' 'none proxy 1,2,4,6,8,12,16,24,32 64 3 proxy' 'full rgb 1,2,4,6,8,12 64 3 rgb' 'none proxy 16,24,32 128 5 loft' 'gray render,rgb 1,4,8 64 3 gray' 'none physics 32 64 3 physics32' 'none proxy 32 128 5 low'
do
   id=${setup##* }
   if test "$id" = loft; then export PING_LOFT=1; elif test "$id" = low; then export PING_LOFT=low; else export PING_LOFT=0; fi
   bash run.sh $setup > "data/$id.log" 2>&1 || { tail -25 "data/$id.log"; exit 1; }
   cp "$id.jsonl" data/
done
python3 report.py
