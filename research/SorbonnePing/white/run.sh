#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ "${1:-verify}" = verify ]; then
    exec "${SORBONNE_PYTHON:-python3}" -B verify.py
fi
if [ "$(uname -s)" = Darwin ]; then
    envroot=${SORBONNE_LAB:-"$(cd ../../../../new-chat-2/outputs/Sorbonne && pwd)"}
    scene=${SORBONNE_SCENE:-"$envroot/MacPhysics"}
    py=${SORBONNE_PYTHON:-"$HOME/projects/so-arm101/.venv/bin/python"}
    export MUJOCO_GL=disable
else
    envroot=${SORBONNE_LAB:-"$HOME/sorbonne-sim/policy125"}
    scene=${SORBONNE_SCENE:-"$envroot/../results/project-d415"}
    py=${SORBONNE_PYTHON:-"$envroot/../.venv/bin/python"}
    export MUJOCO_GL=egl
fi
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH="$envroot:$scene" PYTHONDONTWRITEBYTECODE=1
case "$1" in
  train) "$py" flights.py; "$py" forecast.py ;;
  camera) "$py" models.py; "$py" sensor.py; "$py" calibrate.py ;;
  first) "$py" sample_rgb.py 384; "$py" rgb_score.py ;;
  score) "$py" rgb_score.py ;;
  series) "$py" closed.py 24 high low; "$py" verify.py ;;
  *) echo 'verify | train | camera | first | score | series'; exit 1 ;;
esac
