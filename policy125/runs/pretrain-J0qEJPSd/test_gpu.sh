#!/bin/bash
set -eu
for run in measure projection xyz evaluate; do
    case $run in
        measure) arg=measure; name=speed ;;
        evaluate) arg=evaluate; name=evaluation ;;
        *) arg="learn --kind $run"; name=$run ;;
    esac
    if [[ "${PING_KIN:-0}" = 1 ]]; then name=kin-$name; fi
    bash gpu.sh pilot.py $arg --count 48 > "$name.log" 2>&1 || { tail -40 "$name.log"; exit 1; }
    tail -6 "$name.log"
done
