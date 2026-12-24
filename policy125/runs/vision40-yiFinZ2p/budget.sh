#!/bin/bash
# Serial wall-clock accounting, including EGL processes on the same physical device.
set -euo pipefail
cd "$(dirname "$0")"
exec 8>.gpu.lock
flock -w 10 8 || exit 75
tag=$1; max=$2; shift 2
[[ ! -e inflight ]]
spent=$(awk '{s+=$2} END{print s+0}' ledger 2>/dev/null || echo 0)
left=$((2380-spent))
(( left>8 ))
if ((max>left)); then max=$left; fi
start=$(date +%s); echo "$start $tag $max" >inflight
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,nounits -l 5 8>&- > "logs/$tag-gpu.csv" &
mon=$!
export VISION_DEADLINE=$((start+max-6))
finish() {
  rc=$?
  kill "$mon" 2>/dev/null || true
  wait "$mon" 2>/dev/null || true
  echo "$tag $(($(date +%s)-start+1)) $start $rc" >>ledger
  mv inflight "logs/$tag-time"
}
trap finish EXIT
timeout -k 4s "${max}s" "$@"
