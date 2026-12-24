"""Local optical approximation. Rasterize the projected sphere on a fixed wrist background."""
from pixels import optics,cv,np
from sorbonne.model import cameras
from pathlib import Path
def render_local(task):
    background=cv.imread(str(Path(__file__).with_name('background.webp')))[:,:,::-1].copy()
    K,D=optics('wrist')
    # Precompute unit viewing rays at 3x3 subsamples. Coverage is averaged into 424x240 RGB.
    v,u=np.indices((720,1272))
    pts=(np.stack([u,v],-1).astype(float).reshape(-1,1,2)-1)/3
    ray=cv.undistortPoints(pts,K,D).reshape(-1,2)
    rays=np.c_[ray,np.ones(len(ray))]
    rays=(rays/np.linalg.norm(rays,axis=1)[:,None]).reshape(720,1272,3).astype('f')
    zero=np.zeros(3)
    def capture(links,objects):
        T=cameras(links)['wrist']
        p=(objects['ball']['pose'][:3,3]-T[:3,3])@T[:3,:3]
        uv=cv.projectPoints(p[None,:],zero,zero,K,D)[0].ravel()
        i,j=np.rint(uv).astype(int);r=32
        if p[2]<=.02 or i+r<=0 or j+r<=0 or i-r>=424 or j-r>=240:
            return dict(wrist=background)
        x,y=max(0,i-r),max(0,j-r)
        limx,limy=min(424,i+r),min(240,j+r)
        view=rays[y*3:limy*3,x*3:limx*3]
        # The ray intersects the 20 mm sphere iff the perpendicular distance is <= radius.
        dot=view@p.astype('f')
        hit=dot*dot>=p@p-.020**2
        alpha=cv.resize(hit.astype('f'),(limx-x,limy-y),interpolation=cv.INTER_AREA)[:,:,None]
        image=background.copy()
        portion=image[y:limy,x:limx]
        portion[:]=portion*(1-alpha)+alpha*[203.,191.,178.]
        return dict(wrist=image)
    task.e.scene.capture=capture
