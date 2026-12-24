"""Attach the Sorbonne project-d415 renderer to the ordinary MacPhysics task on Linux."""
from flights import *
from dataclasses import replace
import cv2 as cv
def render_on(task,views=('wrist','left'),quality='fast'):
    from sorbonne import gl
    from sorbonne.render import Renderer
    import trimesh
    s=task.e.scene
    def records(cfg,spec):
        from models import solids
        for rec in original(cfg,spec):
            if rec['owner'] not in ('racket','ball'):yield rec
        for name,m,c,rough in solids():
            owner='ball' if name in ('white','ink') else 'racket'
            v=m.triangles.reshape(-1,3)
            n=m.vertex_normals[m.faces].reshape(-1,3)
            if name!='white' and not name.startswith('handle'):
                n=np.repeat(m.face_normals,3,axis=0)
            data=np.column_stack([v,n,np.zeros((len(v),2))]).astype('f')
            yield dict(owner=owner,path='/Props/'+name,data=data,material='prop',diffuse=c,metal=0.,rough=rough,tex=None)
    s.cfg=replace(s.cfg,cameras=views,quality=quality);s.quality=quality
    original=gl.records
    gl.records=records
    try:
        s.renderer=Renderer(s);s.renderer.reset(s.specs)
    finally:gl.records=original
    print('EGL',s.renderer.device.driver,quality,views,'lag',task.e.lag,flush=True)
    import os
    room=os.getenv('PING_ROOM')
    if room:
        from room import attach
        attach(s,records,room)
    return s.renderer
