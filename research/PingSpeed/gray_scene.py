"""Dynamic geometry over raster clear color, only inside each test worker."""

import os

import numpy as np


def attach(task, names, render_on):
    from sorbonne import gl

    os.environ.pop("PING_ROOM", None)
    records = gl.records
    room = gl.room_meshes
    mode = gl.MODES["fast"]

    def dynamic(cfg, spec):
        for r in records(cfg, spec):
            if r["owner"]:
                yield r

    try:
        gl.records = dynamic
        gl.room_meshes = lambda: []
        gl.MODES["fast"] = (*mode[:3], 0)
        render_on(task, names)
    finally:
        gl.MODES["fast"] = mode
        gl.records = records
        gl.room_meshes = room
    scene = task.e.scene
    capture = scene.capture

    def verify(links, objs):
        images = capture(links, objs)
        if not getattr(verify, "test", False):
            raw = scene.renderer.native
            coverage = [
                float(
                    (np.max(np.abs(raw[key].astype(np.int16) - [66, 66, 64]), axis=2) <= 2).mean()
                )
                for key in names
            ]
            print("clear coverage", coverage, flush=True)
            assert max(coverage) > 0.25
            verify.test = True
        return images

    scene.capture = verify
