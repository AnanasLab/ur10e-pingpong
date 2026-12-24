#!/bin/bash
set -eu
vendor="$HOME/sorbonne-sim/policy125/runs/pingnano-20261214-5ocuuk3r/vendor"
exec docker run --rm --network none --gpus device=0 --shm-size=6g --user "$(id -u):$(id -g)" \
-e PYTHONPATH=/vendor -e HOME=/work/cache -e YOLO_CONFIG_DIR=/work/cache -e MPLCONFIGDIR=/work/cache/mpl \
-e YOLO_OFFLINE=true -e NVIDIA_TF32_OVERRIDE=0 -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
-e VISION_DEADLINE -e SAMPLES -v "$vendor:/vendor:ro" -v "$PWD:/work" -w /work --entrypoint /bin/bash real2sim/geometry:sm120 \
-c 'exec bash mps timeout -k 2s "$((VISION_DEADLINE-$(date +%s)+3))s" python -u "$@"' run "$@"
