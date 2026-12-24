#!/bin/bash
set -eu
vendor=${PING_VENDOR:-"$HOME/sorbonne-sim/policy125/runs/pingnano-20261214-5ocuuk3r/vendor"}
exec docker run --rm -i --network none --gpus device=0 --shm-size=1g --user "$(id -u):$(id -g)" \
  -e NVIDIA_TF32_OVERRIDE=0 -e PING_KIN="${PING_KIN:-0}" -e PYTHONPATH=/vendor -e HOME=/work/cache -e YOLO_CONFIG_DIR=/work/cache -e MPLCONFIGDIR=/work/cache/mpl -e YOLO_OFFLINE=true \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$vendor:/vendor:ro" -v "$PWD:/work" -w /work --entrypoint python real2sim/geometry:sm120 -u "$@"
