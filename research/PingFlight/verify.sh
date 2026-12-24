#!/bin/bash
set -eu
cd "$(dirname "$0")"
py=${SORBONNE_PYTHON:-python3}
if [ -z "${SORBONNE_PYTHON:-}" ] && [ -x "$HOME/projects/so-arm101/.venv/bin/python" ]; then py="$HOME/projects/so-arm101/.venv/bin/python"; fi
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" -W error check_states.py
"$py" -W error score.py
"$py" -W error score.py --contrast
"$py" -W error score.py --holdout
"$py" -W error diagnose.py
"$py" -W error diagnose.py --contrast
"$py" -W error tabulate_results.py
if [ "${1:-}" = arm ]; then
  lab=${SORBONNE_LAB:-"$(cd ../../../new-chat-2/outputs/Sorbonne && pwd)"}
  export PYTHONPATH="$lab:${SORBONNE_SCENE:-$lab/MacPhysics}" MUJOCO_GL=disable
  "$py" -W error observations.py
  "$py" -W error arm_forecast.py
  "$py" -W error nano_arc.py
fi
"$py" -W error report_holdout.py
"$py" -W error viewport.py
"$py" -W error nano_metrics.py
