#!/bin/bash
set -eu
trap 'touch FIT_ERROR' ERR
for ((i=0;i<180;i++)); do if [ -f READY ]; then break; fi; if [ -f DATERROR ]; then exit 1; fi; sleep 2; done
test -f READY
bash container.sh train.py >training.log 2>&1
test -f run/fit/weights/best.pt
touch FIT_OK
