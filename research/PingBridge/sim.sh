#!/bin/bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
dest="$here/$1"
mkdir "$dest"
io=$(mktemp -d)
cid=$(docker run --pull=never --detach --network none --hostname ursim --add-host ursim:127.0.0.1 --env ROBOT_MODEL=UR10 universalrobots/ursim_e-series:5.22)
client=""
cleanup(){
  docker exec "$cid" tail -n 60 /ursim/URControl.log /ursim/log_history.txt > "$dest/controller.log" || true
  if test -n "$client"; then docker logs --tail 30 "$client" >"$dest/client.log" 2>&1; docker rm -f "$client" >/dev/null; fi
  docker rm -f "$cid" >/dev/null
  unlink "$io/30004" 2>/dev/null || true
  unlink "$io/30002" 2>/dev/null || true
  rmdir "$io"
}
trap cleanup EXIT
test "$(docker inspect -f '{{.HostConfig.NetworkMode}}' "$cid")" = none
client=$(docker run --pull=never --detach --network "container:$cid" --user "$(id -u):$(id -g)" -v "$here:/src/jog:ro" -v "$PWD/ursim:/src/ursim:ro" -v "$io:/io" python:3.11-slim-bookworm python -B /src/jog/bridge_sim.py)
for i in {1..145}; do
  if test -S "$io/30004" && test -S "$io/30002";then break;fi
  sleep 1
done
./run -B -u "$here/execute.py" --ursim "$io" --output "$dest"
