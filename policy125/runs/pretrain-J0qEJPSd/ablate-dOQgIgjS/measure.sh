#!/bin/bash
set -eu
export PING_VENDOR=$HOME/sorbonne-sim/policy125/runs/pingnano-20261214-5ocuuk3r/vendor
mkdir -p cache
for m in "${@}"; do
    MODE=$m bash run.sh capture.py > "$m.log" 2>&1 || { tail -45 "$m.log"; exit 1; }
    grep -E "^(FBO|31 )" "$m.log"
done
