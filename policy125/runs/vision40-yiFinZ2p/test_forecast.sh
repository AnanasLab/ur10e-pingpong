#!/usr/bin/env bash
# Isolate this run from other evaluations, leave calibrated weights immutable.
set -euo pipefail
cd "$(dirname "$0")"
test ! -e predicted && test ! -e inflight || exit 2
sha256sum -c vision.sha256
mkdir -p predicted/{cache,logs,eval}
cp -r common *.py *.sh arm.json views.json modes.jsonl vision.pt pose.npz policy.npz predicted/
if [[ -f forecast_src/live.py ]]; then cp forecast_src/{live,fast}.py predicted/; fi
ln traj.npz predicted/traj.npz
cp eval/all.npz predicted/eval/
touch predicted/only_corrected predicted/planned_reset_enabled
bash budget.sh prediction 88 bash -c 'cd predicted && bash live.sh 12 2' >logs/prediction.log 2>&1
cp predicted/eval/live.json eval/live_planned.json
echo "complete $(date -Iseconds)"
