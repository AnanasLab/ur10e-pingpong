#!/bin/bash
set -eu
py="$1"
prefix="${2:-}"
render=""
if [ "$prefix" = loc ]; then render=--local; fi
pair(){
  out=${prefix}$1;shift
  "$py" exact.py "$out" $render --batch "$@" >"$out.log"
}
pair ordered --cam-jitter 25 & p=$!
pair orderedboth --cam-jitter 25 --cmd-jitter 8 & q=$!
pair shifted --cmd 78 --estimate 78
wait "$p"
wait "$q"
