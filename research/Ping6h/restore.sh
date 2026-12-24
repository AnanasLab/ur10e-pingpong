#!/bin/bash
set -eu
cd "$(dirname "$0")"
[ -e paused ] || exit 0
view=sorbonne-policy-view.service
if [ "$(systemctl --user show "$view" -p MainPID --value)" = 239998 ];then
    if [ -f sigstop ];then
        systemctl --user kill --kill-whom=all --signal=CONT "$view"
    else
        systemctl --user thaw "$view"
    fi
fi
mv paused restored
date --iso-8601=seconds >>restored
