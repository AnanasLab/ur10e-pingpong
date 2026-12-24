#!/bin/bash
set -euo pipefail
test ! -e inflight && test ! -e eval || exit 1
sha256sum -c vision.sha256
test $(cat variant-*.jsonl | wc -l) = 3524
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
