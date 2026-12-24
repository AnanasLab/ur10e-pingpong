#!/bin/bash
set -eu
cd "$(dirname "$0")/../../PingLimits"
H="${SORBONNE:-$PWD/../../../new-chat-2/outputs/Sorbonne}"
export PYTHONPATH="$PWD/common:$H:$H/MacPhysics" MUJOCO_GL=disable VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for j in 0 1 2 3; do "${PYTHON:-$HOME/projects/so-arm101/.venv/bin/python}" -B ../Ping6h/native/verify.py "$j" & done
wait
wc -l ../Ping6h/native/check?.jsonl
