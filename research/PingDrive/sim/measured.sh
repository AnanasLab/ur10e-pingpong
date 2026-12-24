#!/bin/bash
set -euo pipefail
vendor="$HOME/sorbonne-sim/policy125/runs/pingnano-20261214-5ocuuk3r/vendor"
test -d "$vendor"
mkdir -p cache
sha256sum *.py *.json *.npz > measured-hashes.txt
exec docker run --rm --init --network none --gpus device=0 --shm-size=1g --user "$(id -u):$(id -g)" \
    -e NVIDIA_TF32_OVERRIDE=0 -e PYTHONPATH=/vendor -e HOME=/work/cache \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$vendor:/vendor:ro" -v "$PWD:/work" -w /work --entrypoint /usr/bin/timeout real2sim/geometry:sm120 \
    --kill-after=5s 420s python -u measured.py "$@"
