#!/bin/bash
set -eu
exec docker run --rm --network none --gpus device=0 --shm-size=2g --user "$(id -u):$(id -g)" -e PYTHONPATH=/work/vendor -e HOME=/work/cache -e YOLO_CONFIG_DIR=/work/cache -e MPLCONFIGDIR=/work/cache/mpl -e YOLO_OFFLINE=true -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/work" -w /work --entrypoint python real2sim/geometry:sm120 -u "$@"
