#!/usr/bin/env bash
# Same ids, exposures, trajectories, geometry, noise and checkpoints. Flip the racket.
set -euo pipefail
cd "$(dirname "$0")"
test ! -e sides && test ! -e inflight || exit 2
sha256sum -c vision.sha256
mkdir -p sides/{cache,logs}
cp -r common *.py *.sh arm.json views.json modes.jsonl vision.pt pose.npz policy.npz sides/
if [[ -f paired_src/live.py ]]; then cp paired_src/live.py sides/; fi
(cd sides && bash run.sh side_inputs.py flip)
bash budget.sh paired 107 bash -c 'cd sides && bash render.sh 2120 2712 synth 6 && bash gpu.sh evaluate.py --out eval' >logs/paired.log 2>&1
(cd sides && bash run.sh side_inputs.py predict && bash run.sh metrics.py eval >logs/metrics.log)
(cd sides && bash cpu.sh check_control.py eval cpu >logs/control.log 2>&1) &
pid=$!
left=$((2380-$(awk '{s+=$2} END{print s}' ledger)))
echo "RGB $(date -Iseconds) budget $left"
if ((left>200)); then
  if ((left<305)); then touch sides/only_corrected; fi
  bash budget.sh pairedlive "$left" bash -c 'cd sides && bash live.sh 32 2' >logs/pairedlive.log 2>&1
fi
wait "$pid"
echo "complete $(date -Iseconds)"
