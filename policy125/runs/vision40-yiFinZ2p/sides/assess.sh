#!/bin/bash
set -eu
bash gpu.sh evaluate.py --weights vision.pt --batch 20 >logs/eval.log 2>&1
bash run.sh regress.py eval >logs/regress.log 2>&1
bash run.sh metrics.py eval >logs/metrics.log 2>&1
bash gpu.sh shapefit.py >logs/shapefit.log 2>&1
bash gpu.sh speed.py >logs/speed.log 2>&1
echo done
