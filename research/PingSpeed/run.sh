#!/bin/bash
set -eu
cd "$(dirname "$0")"
root=$HOME/sorbonne-sim
export PING_ROOM="$root/results/ceiling-d405/room-next/clear" PING_DETECTOR=chroma
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/common:$root/policy125:$root/results/ceiling-d405/sim"
exec "$root/.venv/bin/python" -u drive_bench.py "$@"
