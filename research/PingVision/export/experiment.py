"""Matched free-flight trials for the Sorbonne rig. Lengths in m, times in s."""

import json
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
SER = ["218622271876", "333422301701", "341522301364"]


@lru_cache(None)
def lens(j, size):
    for r in map(json.loads, Path(__file__).with_name("modes.jsonl").read_text().splitlines()):
        if r["sn"] == SER[j] and r.get("size") == list(size):
            fx, fy, x, y = r["K"]
            d = np.array(r["D"])
            if j:
                x, y = size[0] - 1 - x, size[1] - 1 - y
                d[2:4] *= -1
            return np.array([[fx, 0, x], [0, fy, y], [0, 0, 1.0]]), d
    raise ValueError((j, size))


@lru_cache(None)
def mapping(j, size):
    from sorbonne.model import RIG

    r = RIG[["wrist", "left", "right"][j]]
    orig = np.array(r["K"])
    K, d = lens(j, size)
    w, h = size
    # D455 frames in the shared rig have both axes reversed. D and K already account for this.
    A = orig @ np.linalg.inv(K)
    return A[:2], tuple(r["size"])


def resize(im, j, size):
    A, src = mapping(j, size)
    assert src == im.shape[1::-1]
    if A[0, 0] > 1.3:
        im = cv.GaussianBlur(im, (5, 5), 0.36 * A[0, 0])
    return cv.warpAffine(
        im, A, size, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_REPLICATE
    )
