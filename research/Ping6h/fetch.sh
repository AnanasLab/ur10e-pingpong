#!/bin/bash
# Pull only logs and small checkpoints from this specific training run.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p remote
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=28 "${UR10E_SSH_HOST:?Set UR10E_SSH_HOST to an SSH config alias}" 'set -e; cd /home/robot/sorbonne-sim/policy125/runs/ping6h-20261214-jkL6wK9z; tar -czf - bench.jsonl large.jsonl large.py sha256.txt finish.txt deadline run/config.json run/status.json run/metrics.jsonl run/best.npz run/best.pt run/last.npz run/last.pt gpu.csv' | tar -xzf - -C remote
tail -1 remote/run/metrics.jsonl
