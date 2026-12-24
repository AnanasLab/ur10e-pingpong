#!/bin/bash
# Pull only logs and small checkpoints from this specific training run.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p remote
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=28 "${UR10E_SSH_HOST:?Set UR10E_SSH_HOST to an SSH config alias}" 'set -e; cd /home/robot/sorbonne-sim/policy125/runs/grip15-06hSM9mQ; tar -czf - sha256.txt finish.txt deadline run/config.json run/status.json run/metrics.jsonl run/best.npz run/best.pt run/last.npz run/last.pt gpu.csv duration/*minute.json duration/*minute.npz duration/minute.log finished restored audit-grip/paired.npz audit-grip/final-minute.npz audit-grip/final-minute.json audit-grip/audit.log' | tar -xzf - -C remote
tail -1 remote/run/metrics.jsonl
