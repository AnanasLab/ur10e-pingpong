#!/bin/bash
set -eu
export WORKERS=6
export SAMPLES="${2:-2}"
if [[ -e rgb-tmp ]];then mv rgb-tmp "bus-$(date +%s)"; fi
mkdir -p rgb-tmp
ids=''
for ((j=0;j<WORKERS;j++));do
   WORKER=$j bash run.sh live_render.py >"logs/live-$j.log" 2>&1 &
   ids="$ids $!"
done
rc=0
bash gpu.sh live.py "$1" || rc=$?
if ((rc)); then
  for i in $ids;do kill "$i" 2>/dev/null || true;done
fi
for i in $ids;do wait "$i" || rc=1;done
exit "$rc"
