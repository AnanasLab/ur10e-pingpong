#!/usr/bin/env bash
# Run inside the experiment directory on the simulator host. No robot or cameras.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p cache
export PING_VENDOR="${PING_VENDOR:-$HOME/sorbonne-sim/policy125/runs/pingnano-20261214-5ocuuk3r/vendor}"
tag="${TAG:-night-tiny}"
cmd=(bash gpu.sh train.py --arch tiny --tag "$tag" --n 4096 --tests 2048
     --seed 731 --interval "${INTERVAL:-256}" --updates "${UPDATES:-7630}" --seconds "${SECONDS_LIMIT:-21600}")
if [[ -e $tag.pt ]]; then cmd+=(--resume); fi
"${cmd[@]}" 2>&1 | tee -a "$tag.log"
