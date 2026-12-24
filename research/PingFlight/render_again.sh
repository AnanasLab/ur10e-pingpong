#!/bin/bash
set -eu
cd "$(dirname "$0")"
lab=${SORBONNE_LAB:-"$HOME/sorbonne-sim/policy125"}
py=${SORBONNE_PYTHON:-"$lab/../.venv/bin/python"}
export PING_DETECTOR=chroma PING_ROOM=${PING_ROOM:-"$lab/../results/ceiling-d405/room-next/clear"}
export PYTHONPATH="$lab:${SORBONNE_SCENE:-$lab/../results/ceiling-d405/sim}" MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
dest=$(mktemp -d "$PWD/repeat-XXXXXXXX")
echo "$dest"
cp -R common *.py modes.jsonl dataset.sh contrast.sh holdout.sh "$dest/"
cd "$dest"
bash dataset.sh "$py"
bash contrast.sh "$py"
bash holdout.sh "$py"
