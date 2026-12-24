#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
src="../shadow-paddle-1758a"
work=$(mktemp -d vision.XXXXXXXX)
cp "$src"/{vision.py,vision.pt,pose.py,trackgpu.sh,feed.py} "$work/"
cp {optical.py,tracker.py,entry_gate.py,camera.py,views.json,stream.py} "$work/"
cd "$work"
mkdir cache
echo "Camera session $work"
export VISION_DEADLINE=$(($(date +%s)+100))
bash trackgpu.sh optical.py 70 &
pid=$!
trap 'touch stop finished' EXIT
for k in $(seq 1 200); do
    test ! -e ready || break
    kill -0 "$pid" || { wait "$pid"; exit 1; }
    sleep .15
done
test -e ready
PYTHONPATH="$HOME/.local/share/sorbonne-align/sdk" "$HOME/sorbonne-sim/.venv/bin/python" -u feed.py 70
wait "$pid"
