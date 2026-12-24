set -eu
sec=$1
export VISION_DEADLINE=$(($(date +%s)+sec+70))
sha256sum best.npz
bash trackgpu.sh shadow.py "$sec" &
pid=$!
for k in $(seq 1 200); do
    test ! -e ready || break
    kill -0 "$pid" || { wait "$pid"; exit 1; }
    sleep .15
done
test -e ready
PYTHONPATH="$HOME/.local/share/sorbonne-align/sdk" "$HOME/sorbonne-sim/.venv/bin/python" -u feed.py "$sec"
wait "$pid"
