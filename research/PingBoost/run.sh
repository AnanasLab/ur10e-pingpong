#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ "${1:-analyse}" = analyse ]; then
    exec "${SORBONNE_PYTHON:-python3}" -B analyse.py
fi
if [ "$(uname -s)" = Darwin ]; then
    envroot=${SORBONNE_LAB:-"$(cd ../../../new-chat-2/outputs/Sorbonne && pwd)"}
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
  drops) "$py" drop.py ;;
  check) "$py" smoke.py ;;
  video) "$py" film.py ;;
  gpu) "$py" capture.py test30 1152 24 .30 20
       "$py" contact_check.py 45 rgb 24 1152
       "$py" sensitivity.py
       "$py" boost_test.py 25
       "$py" boost_test.py 45
       "$py" delay_test.py
       "$py" spectator.py 1152
       "$py" analyse.py ;;
  *) echo 'analyse | drops | check | video | gpu'; exit 1 ;;
esac
