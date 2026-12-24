#!/bin/bash
# One device exclusively for the stages of this experiment. Do not interfere with other services.
set -euo pipefail
cd "$(dirname "$0")"
while [[ -e inflight ]]; do
  read -r start tag budget <inflight
  (( $(date +%s) <= start + budget + 12 ))
  sleep 3
done
test -s runs/nano/weights/best.pt
test ! -e vision.pt
cp runs/nano/weights/best.pt vision.pt
sha256sum vision.pt > vision.sha256
echo "shapes $(date -Iseconds)"
bash budget.sh shapes 128 bash shapes.sh >logs/shapes.log 2>&1
echo "assess $(date -Iseconds)"
bash budget.sh assess 304 bash assess.sh >logs/assess.log 2>&1
sha256sum pose.npz >>vision.sha256
bash cpu.sh check_control.py eval cpu >logs/control.log 2>&1 &
controlpid=$!
spent=$(awk '{s+=$2} END{print s}' ledger)
left=$((2380-spent))
n=32
samples=2
if ((left<490)); then n=24;fi
if ((left<375)); then n=20; samples=1;fi
if ((left<250)); then n=12;fi
if ((left>155)); then
    echo "closed_loop $(date -Iseconds) $n $samples $left"
    bash budget.sh live "$left" bash live.sh "$n" "$samples" >logs/live.log 2>&1
fi
wait "$controlpid"
echo "complete $(date -Iseconds)"
