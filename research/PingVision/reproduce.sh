#!/bin/bash
# Run from a fresh sibling of the original runs folder, never in an active run.
set -euo pipefail
cd "$(dirname "$0")"
test ! -e ledger && test ! -e data && test ! -e runs && test ! -e vision.pt || exit 2
mkdir -p logs cache
nano=../pingnano-20261214-5ocuuk3r
cp "$nano/best.pt" ball_init.pt
cp ../grip15-06hSM9mQ/run/best.npz policy.npz
bash budget.sh traj 65 bash gpu.sh trajectories.py >logs/trajectories.log 2>&1
bash budget.sh sample 65 bash run.sh capture.py >logs/sample.log 2>&1
bash budget.sh render2 565 bash render.sh 0 2744 synth 6 >logs/render2.log 2>&1
bash run.sh verify.py >logs/check.log
bash run.sh pose.py >logs/ideal.log
bash budget.sh seg 1510 bash gpu.sh fit.py nano 56 >logs/seg.log 2>&1
bash after.sh >logs/post.log 2>&1
bash run.sh demo.py
