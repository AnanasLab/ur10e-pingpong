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
        for rec in original(cfg,spec):
            if rec['owner']=='racket':
                yield dict(rec,diffuse=[.22,.08,.012])
                m=trimesh.creation.cylinder(radius=1.,height=.012,sections=48)
                m.apply_scale([.076,.079,1.]);m.apply_translation([0,-.129,0])
                v=m.triangles.reshape(-1,3)
                n=np.repeat(m.face_normals,3,axis=0)
                data=np.column_stack([v,n,np.zeros((len(v),2))]).astype('f')
                yield dict(rec,path='/Props/blade',data=data,diffuse=[.42,.012,.018],rough=.68)
            elif rec['owner']=='ball':
                yield dict(rec,diffuse=[1.,.25,.005],rough=.8)
            else:yield rec
    s.cfg=replace(s.cfg,cameras=views,quality=quality);s.quality=quality
    original=gl.records
    gl.records=records
    try:
        s.renderer=Renderer(s);s.renderer.reset(s.specs)
    finally:gl.records=original
    print('EGL',s.renderer.device.driver,quality,views,'lag',task.e.lag,flush=True)
    return s.renderer
def wrist(im):
    return cv.resize(im,(424,240),interpolation=cv.INTER_AREA)
def check(task):
    o=task.reset(); start=time.monotonic()
    for k in range(49):
        if o['image'] is not None and k in [12,19,26,34,41,48]:
            stamp,q,images=task.e.latest
            for key,img in images.items():
                if key=='wrist':img=wrist(img)
                cv.imwrite(f'check/{key}{stamp:02d}.png',img[:,:,::-1])
            print('readout',k,stamp,round(o['image_age'],3),flush=True)
        o=task.e.step(issue(task.e.controller,o,k+1,1.45),task.width)
    print('run_s',time.monotonic()-start)
if __name__=='__main__':
    Path('check').mkdir(exist_ok=True)
    with Task(False,width=.0285) as task:
        render_on(task)
        check(task)
