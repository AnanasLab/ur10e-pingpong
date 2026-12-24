"""SceneAtlas room-next/clear for the Sorbonne fast renderer, with the same dynamic props."""
import os,hashlib
from pathlib import Path
import numpy as np
from room_tone import CameraColor

def attach(scene,records,folder):
    from sorbonne import bake_matte,bake_project
    from sorbonne.bake_stream import Stream
    from sorbonne.model import cameras
    folder=Path(folder).resolve()
    for path in (folder/'data/direct.npz',folder/'data/tone.json'):
        print(path,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    camera=scene.renderer
    assert camera.stream is None
    root,old=bake_project.ROOT,bake_matte.records
    bake_project.ROOT=folder
    # Foreground geometry must exactly match the meshes used by fast, including ball and bat.
    bake_matte.records=records
    try:
        stream=Stream(scene.cfg,scene.specs,camera.responses)
        mark=bake_matte.tag
        def tag(row,spec):
            if row['owner']=='ball':return 91
            if row['owner']=='racket' and row['path'] in ('/Props/red','/Props/black'):
                return 92 if row['path'].endswith('red') else 93
            return mark(row,spec)
        bake_matte.tag=tag
        try:
            mask=stream.pool.submit(bake_matte.Matte,stream.h.mask.c,scene.cfg,scene.specs,camera.responses).result()
        finally:
            bake_matte.tag=mark
        def labels(L,O):
            def draw():
                mask.pose(L,O)
                data={}
                for name,T in cameras(L).items():
                    if name in mask.targets:
                        mask.draw(name,T)
                        data[name]=mask.get(name)
                return data
            return stream.pool.submit(draw).result()
        scene.labels=labels
    finally:
        bake_matte.records=old
        bake_project.ROOT=root
    assert {'ball','racket'}<=set(stream.h.mask.names)
    color=CameraColor(stream,folder)
    assert 'wrist' in color.p
    capture=scene.capture
    close=camera.close
    def render(links,objects):
        stream.begin(links,cameras(links),objects)
        foreground=dict(capture(links,objects)['rgb'])
        images=stream.finish(foreground)
        if not hasattr(render,'verified'):
            diff=np.abs(foreground['wrist'].astype('i')-images['wrist'])
            print('SceneAtlas first image RGB MAE vs fast',diff.mean(),flush=True)
            assert diff.mean()>0
            render.verified=True
        return images
    def finish():
        try:stream.close()
        finally:close()
    scene.capture=render;camera.close=finish
