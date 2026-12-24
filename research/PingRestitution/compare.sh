#!/bin/bash
set -euo pipefail
py=${PYTHON_EXE:-"$HOME/projects/so-arm101/.venv/bin/python"}
case "$1" in
tuned)
    w=remote/run/best.npz
    "$py" -Bu trace.py tuned "$w" base >profiles/tuned.log
    "$py" -Bu paired.py tuned "$w" >tuned.log
    "$py" -Bu compare_limits.py tuned "$w" mid_joint >tuned-high.log
    "$py" -Bu stress.py tuned "$w" base >stress-tuned.log
    "$py" -Bu stress.py tuned-high "$w" mid_joint >stress-tuned-high.log
    ;;
raised)
    w=raised/remote/run/best.npz
    "$py" -Bu trace.py raised "$w" mid_joint >profiles/raised.log
    "$py" -Bu compare_limits.py raised "$w" mid_joint >raised.log
    "$py" -Bu stress.py raised "$w" mid_joint >stress-raised.log
    ;;
esac
