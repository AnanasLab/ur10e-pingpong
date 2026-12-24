#!/bin/bash
# Fetch only immutable, completed outputs of this experiment. Run from the Mac.
set -euo pipefail
cd "$(dirname "$0")"
dest=$(mktemp -d "$PWD/retrieved.XXXXXXXX")
machine=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=28 "${UR10E_SSH_HOST:?Set UR10E_SSH_HOST to an SSH config alias}")
"${machine[@]}" 'set -eu;cd /home/robot/sorbonne-sim/policy125/runs/vision40-yiFinZ2p; test ! -e inflight; files=(); for entry in ledger logs/post.log logs/control.log logs/shapefit.log logs/live.log logs/regress.log runs/nano/results.csv runs/nano/args.yaml trial/models.json trial/control.json trial/tripleHard.npz trial/pose.npz early.pt vision.pt pose.npz vision.sha256 eval/models.json eval/control.json eval/live.json eval/all.npz eval/geometry.json eval/speed.json eval/scores.json eval/diagnostic.csv;do if [ -f "$entry" ]; then files+=("$entry"); fi;done;tar -cf - "${files[@]}"' | tar -xf - -C "$dest"
if [[ -s "$dest/vision.sha256" ]];then
 ( cd "$dest"; shasum -a 256 -c vision.sha256 )
fi
printf '%s\n' "$dest"
