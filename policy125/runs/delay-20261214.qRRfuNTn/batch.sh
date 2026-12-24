#!/bin/bash
set -eu
py="$1"
prefix="${2:-}"
render=""
if [ "$prefix" = loc ]; then render=--local; fi
trap 'echo failed > "${prefix}FAILED"' ERR
pair(){
  out=${prefix}$1;shift
  "$py" exact.py "$out" $render "$@" >"$out.log"
}
pair target25 --save & p=$!
pair target45 --mat 45 & q=$!
pair raw25 --mode old
pair raw45 --mode old --mat 45
echo ok > "${prefix}BASELINES"
wait "$p"
wait "$q"
echo ok > "${prefix}EXACT"
pair jitter --cam-jitter 25 & p=$!
pair skew --cmd 78 & q=$!
pair both --cam-jitter 25 --cmd-jitter 8
wait "$p"
wait "$q"
echo OK >"${prefix}DONE"
