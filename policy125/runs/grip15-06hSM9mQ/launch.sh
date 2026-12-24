#!/bin/bash
# One self-contained run. Invoked by systemd in the run directory.
set -euo pipefail
view=sorbonne-policy-view.service
render_pid=239998
job=ping-grip-15m-914207
vendor=${PING_VENDOR:-"$HOME/sorbonne-sim/policy125/runs/pingnano-20261214-5ocuuk3r/vendor"}
test -d "$vendor"
test ! -f deadline
test "$(systemctl --user show "$view" -p MainPID --value)" = "$render_pid"
test "$(systemctl --user show "$view" -p FreezerState --value)" = running
restore() {
   if [ -n "${mon:-}" ];then kill "$mon" 2>/dev/null || true; fi
   if [ -f paused ];then bash ./restore.sh;fi
}
trap restore EXIT
trap 'exit 143' TERM INT
# Independent fallback for the UI in case the main launcher disappears.
systemd-run --user --quiet --unit="$job-restore" --on-active=16min --timer-property=AccuracySec=1s /bin/bash "$PWD/restore.sh"
touch paused
if ! systemctl --user freeze "$view"; then
    systemctl --user kill --kill-whom=all --signal=STOP "$view"
    touch sigstop
fi
systemctl --user show "$view" -p FreezerState -p MainPID
systemctl --user is-active sorbonne-policy-125.service
sha256sum *.py *.sh *.npz arm.json views.json > sha256.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.free,power.draw,temperature.gpu,clocks.sm --format=csv,nounits -l 10 >gpu.csv &
mon=$!
end=$(($(date +%s)+900))
echo "$end" >deadline
date -d "@$end" --iso-8601=seconds > finish.txt
# The deadline is shared by every retry. Nothing can extend the window.
for trial in 1 2 3; do
    left=$((end-$(date +%s)))
    if (( left<=30 ));then exit 1;fi
    echo "$(date --iso-8601=seconds) attempt=$trial remaining=$left"
    n=49152
    if (( trial>1 )) && grep -qi 'out of memory' run.log;then n=24576;fi
    if docker run --name "$job" --rm --init --network none --gpus device=0 --shm-size=1g --user "$(id -u):$(id -g)" \
         -e NVIDIA_TF32_OVERRIDE=0 -e PYTHONPATH=/vendor -e HOME=/work/cache \
         -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
         -v "$vendor:/vendor:ro" -v "$PWD:/work" -w /work --entrypoint /bin/bash real2sim/geometry:sm120 \
         -c 'exec timeout --kill-after=4s "$(($1-$(date +%s)))s" python -u six.py --deadline "$1" --n "$2" --mini "$(($2*2))"' \
         run "$end" "$n" >> run.log 2>&1;then
        echo "$(date --iso-8601=seconds) complete" >finished
        exit 0
    fi
    tail -20 run.log
    sleep 3
done
exit 1
