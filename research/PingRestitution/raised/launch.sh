#!/bin/bash
# Standalone PPO. Only this run directory and read-only Python modules are mounted.
set -euo pipefail
vendor="$HOME/sorbonne-sim/policy125/runs/pingnano-20261214-5ocuuk3r/vendor"
test -d "$vendor"
test ! -e deadline
mkdir -p cache
parent="$1"
test -e "$parent/finished"
test ! -e initial.npz
last=$(python3 -S -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["event"]=="finished"; print(r["best_update"])' "$parent/run/status.json")
cp "$parent/run/best.npz" initial.npz
"$HOME/sorbonne-sim/.venv/bin/python" -B -c 'import numpy as n,sys; a=n.load("initial.npz"); b=n.load(sys.argv[1]); assert set(a)==set(b) and all(n.array_equal(a[k],b[k]) for k in a)' "$parent/run/snapshots/$(printf 'u%07d.npz' "$last")"
echo "$last" >origin

sha256sum *.py *.sh *.npz arm.json views.json > sha256.txt
limit=165
end=$(($(date +%s)+limit))
echo "$end" >deadline
date -d "@$end" --iso-8601=seconds >finish.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw,temperature.gpu --format=csv,nounits -l 10 >gpu.csv &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
for n in 49152 24576; do
    left=$((end-$(date +%s)))
    if (( left < 80 )); then exit 1;fi
    free=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free < 13500 && n==49152 ));then continue;fi
    if (( free < 8200 ));then echo low-memory;exit 1;fi
    if docker run --rm --init --name "$(basename "$PWD")" --network none --gpus device=0 --shm-size=1g --user "$(id -u):$(id -g)" \
        -e NVIDIA_TF32_OVERRIDE=0 -e PYTHONPATH=/vendor -e HOME=/work/cache \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$vendor:/vendor:ro" -v "$PWD:/work" -w /work --entrypoint /bin/bash real2sim/geometry:sm120 \
        -c 'seconds=$(($1-$(date +%s))); test "$seconds" -gt 0 || exit 1; exec timeout --kill-after=3s "${seconds}s" python -u six.py --deadline "$1" --seconds "$3" --n "$2" --mini "$(($2*2))"' \
        run "$end" "$n" "$limit" >>run.log 2>&1; then
        date --iso-8601=seconds >finished
        exit 0
    fi
    tail -8 run.log
    grep -qi 'out of memory' run.log || exit 1
done
exit 1
