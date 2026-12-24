#!/bin/bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/.."
exec 9<"$HOME/basketball/.policy.lock"
flock -n 9
sha256sum --quiet -c unified/verified.sha
(cd "$here" && sha256sum -c profile.sha)
cmp play unified/play
for x in home.py model.py selected.npz ball.py camera.py tracker.py stroke.py execute.py stand.py; do cmp "$here/$x" "unified/$x"; done
mkdir "$here/original"
cp -p unified/{adapter.py,play.py,verified.sha,play} "$here/original/"
for file in unified/adapter.py unified/play.py unified/play play; do
  cp "$here/${file##*/}" "$file.update"
  mv "$file.update" "$file"
done
awk '{print $2}' "$here/original/verified.sha" | xargs sha256sum > unified/verified.sha.update
mv unified/verified.sha.update unified/verified.sha
(cd unified && sha256sum -c "$here/profile.sha")
cmp play unified/play
bash -n play
../../run -B "$PWD/unified/play.py" --help
../../run -B "$PWD/unified/check_cycle.py"
sha256sum --quiet -c unified/verified.sha
