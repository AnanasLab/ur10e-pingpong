#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
mode=${1:-audit}
py=python3
if [ -x "$HOME/projects/so-arm101/.venv/bin/python" ]; then py="$HOME/projects/so-arm101/.venv/bin/python"; fi
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "$mode" in
  audit) exec "${SORBONNE_PYTHON:-$py}" audit.py ;;
  replay) exec "${SORBONNE_PYTHON:-$py}" replay.py ;;
  flip|simulate|render) ;;
  *) echo 'bash run.sh [audit|replay|flip|simulate|render]' >&2; exit 2 ;;
esac
if [ "$(uname -s)" = Darwin ]; then
    lab=${SORBONNE_LAB:-"$(cd ../../../new-chat-2/outputs/Sorbonne && pwd)"}
    scene=${SORBONNE_SCENE:-"$lab/MacPhysics"}
    export MUJOCO_GL=disable
else
    lab=${SORBONNE_LAB:-"$HOME/sorbonne-sim/policy125"}
    scene=${SORBONNE_SCENE:-"$lab/../results/ceiling-d405/sim"}
    py="$lab/../.venv/bin/python"
    export MUJOCO_GL=egl
fi
export PYTHONPATH="$lab:$scene" PING_ROOM=${PING_ROOM:-"$lab/../results/ceiling-d405/room-next/clear"} PING_DETECTOR=chroma
py=${SORBONNE_PYTHON:-$py}
dest=$(mktemp -d "$here/repeat.XXXXXXXX")
echo "$dest"
cp ./*.py batch.sh "$dest"
cd "$dest"
"$py" flip.py
if [ "$mode" = render ]; then "$py" flip_render.py; fi
if [ "$mode" = simulate ]; then
    bash batch.sh "$py" mono 4
    bash batch.sh "$py" three 6
    "$py" audit.py
fi
