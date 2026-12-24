#!/bin/bash
set -eu
cd "$(dirname "$0")"
mode=${1:-analyse}
if [ "$mode" = analyse ]; then
    default=python3
    if [ -x "$HOME/projects/so-arm101/.venv/bin/python" ]; then default="$HOME/projects/so-arm101/.venv/bin/python"; fi
    py=${SORBONNE_PYTHON:-$default}
    "$py" -B analyse.py
    "$py" -B native.py
    "$py" -B arcs.py
    if [ -f clear/FIN ]; then "$py" -B analyse.py clear/; fi
    if [ -f color/FIN ]; then "$py" -B analyse.py color/; "$py" -B arcs.py color/; fi
    if [ -f sweep/FIN ]; then "$py" -B analyse.py sweep/; "$py" -B velocity.py; fi
    if [ -f diagnosis/FIN ]; then "$py" -B diagnose_metrics.py; fi
    exit
fi
if [ "$(uname -s)" = Darwin ]; then
    envroot=${SORBONNE_LAB:-"$(cd ../../../new-chat-2/outputs/Sorbonne && pwd)"}
    scene=${SORBONNE_SCENE:-"$envroot/MacPhysics"}
    py=${SORBONNE_PYTHON:-"$HOME/projects/so-arm101/.venv/bin/python"}
    export MUJOCO_GL=disable
else
    envroot=${SORBONNE_LAB:-"$HOME/sorbonne-sim/policy125"}
    scene=${SORBONNE_SCENE:-"$envroot/../results/project-d415"}
    if [ "$mode" = diagnose ] || [ "$mode" = sweep ] || [ "$mode" = room ] || [ "$mode" = trial-room ]; then scene=${SORBONNE_SCENE:-"$envroot/../results/ceiling-d405/sim"}; fi
    py=${SORBONNE_PYTHON:-"$envroot/../.venv/bin/python"}
    export MUJOCO_GL=egl
fi
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH="$envroot:$scene" PYTHONDONTWRITEBYTECODE=1
case "$mode" in
  check) "$py" test_clock.py ;;
  diagnose) bash diagnose.sh "$py"; "$py" diagnose_metrics.py ;;
  sweep)
    bash sweep.sh "$py"
    PING_DETECTOR=chroma PING_ROOM=${PING_ROOM:-$HOME/sorbonne-sim/results/ceiling-d405/room-next/clear} "$py" save_sweep.py >sweep/replay.log
    "$py" analyse.py sweep/ ;;
  trial-room)
    shift
    export PING_ROOM="${PING_ROOM:-$HOME/sorbonne-sim/results/ceiling-d405/room-next/clear}"
    export PING_DETECTOR=chroma
    "$py" exact.py "$@" ;;
  trial) shift; "$py" exact.py "$@" ;;
  local) bash batch.sh "$py" loc; bash more.sh "$py" loc; "$py" launch.py locstart --local; "$py" analyse.py loc ;;
  room) profile=${2:-color}; bash room.sh "$py" "$profile"; "$py" analyse.py "$profile/" ;;
  gpu) bash gpu.sh "$py"
       for mat in 25 45; do
           "$py" measure.py "old$mat" --mode old --mat "$mat"
           "$py" measure.py "grid$mat" --mat "$mat"
       done
       SORBONNE_PYTHON="$py" bash run.sh analyse ;;
  *) echo 'analyse | check | trial TAG [options] | local | gpu | sweep | diagnose | room | trial-room TAG [options]'; exit 1 ;;
esac
