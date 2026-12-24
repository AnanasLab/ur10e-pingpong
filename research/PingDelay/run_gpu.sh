#!/bin/bash
set -eu
py="$1"
trap 'echo failed > FAILED' ERR
"$py" exact.py target25 --save >target25.log & p=$!
"$py" exact.py target45 --mat 45 >target45.log & q=$!
"$py" exact.py raw25 --mode old >raw25.log
"$py" exact.py raw45 --mode old --mat 45 >raw45.log
echo ok > BASELINES
wait "$p"
wait "$q"
echo ok > EXACT
"$py" measure.py grid25 >grid25.log & p=$!
"$py" measure.py grid45 --mat 45 >grid45.log
wait "$p"
echo OK >DONE
