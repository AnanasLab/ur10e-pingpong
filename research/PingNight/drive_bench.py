"""Synchronous comparison. One Sorbonne process per scene, one batched GPU learner."""

import json
import multiprocessing as mp
import subprocess as sp
import sys
import time

import numpy as np



clock = time.perf_counter


def free():
    v = sp.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()[0]
    return [int(x) for x in v.split(",")] + [
        int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemAvailable")))
        // 1024
    ]


def msg(p, header, a=None, length=0):
    p.stdin.write((header + "\n").encode())
    if a is not None:
        p.stdin.write(np.ascontiguousarray(a, "<f4").tobytes())
    p.stdin.flush()
    if length:
        b = p.stdout.read(4 * length)
        if len(b) != 4 * length:
            raise RuntimeError((len(b), p.poll()))
        return np.frombuffer(b, dtype="<f4")
    return p.stdout.readline().decode().strip()


