#!/bin/bash
set -eu
trap 'touch EVAL_ERROR' ERR
for ((i=0;i<160;i++)); do if [ -f FIT_OK ]; then break; fi; if [ -f FIT_ERROR ]; then echo fail; exit 1; fi; sleep 2; done
test -f FIT_OK
cp run/fit/weights/best.pt best.pt
sha256sum best.pt >best.sha256
bash container.sh evaluate.py > evaluation.log 2>&1
touch EVAL_OK
