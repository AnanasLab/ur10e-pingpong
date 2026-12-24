"""In-process experiment only. The shared calibration on disk remains untouched."""
import numpy as np
def configure_mode(mode):
    import simworker
    from sorbonne.model import RIG
    from sorbonne import render, optics
    if mode=='high':
        return
    assert mode in ('low','raised')
    for j,name in enumerate(simworker.NAMES):
        r=RIG[name]
        size=simworker.SIZES[j]
        K,D=simworker.lens(j,size)
        r.update(size=list(size),K=K.tolist(),D=D.tolist())
        if j and mode=='raised':
            a=np.deg2rad(10.)
            rot=np.eye(4)
            rot[1:3,1:3]=[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]
            for key in ['T_parent_optical','T_reference']:
                r[key]=(np.array(r[key])@rot).tolist()
    old_response, old_optics=render.CameraResponse,optics.Response
    def response(name):
        r=RIG[name]
        orig=old_response(name)
        w,h=r['size']
        K=np.asarray(r['K'])
        k1,k2,p1,p2,k3=r['D']
        y,x=np.indices((h,w),np.float64)
        dx=(x-K[0,2])/K[0,0];dy=(y-K[1,2])/K[1,1]
        x,y=dx,dy
        for _ in range(6):
            rr=x*x+y*y
            radial=1+rr*(k1+rr*(k2+rr*k3))
            x,y=((dx-2*p1*x*y-p2*(rr+2*x*x))/radial,
                 (dy-p1*(rr+2*y*y)-2*p2*x*y)/radial)
        orig.xy=np.stack((np.clip(x*K[0,0]+K[0,2],0,w-1),np.clip(y*K[1,1]+K[1,2],0,h-1)),axis=2).astype('f4')
        return orig
    render.CameraResponse=response
    optics.Response=lambda fn,data:old_optics(fn,dict(data,shape=fn.xy.shape[:2]))
    def identity(im,j,size):
        assert im.shape[:2]==size[::-1]
        return im
    simworker.resize=identity
