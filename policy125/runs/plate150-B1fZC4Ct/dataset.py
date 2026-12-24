"""Produce native camera RGB crops, optical timing and separate labels in Winter."""
import time,sys
import cv2 as cv
from winter150 import *
from sight import Sight,WINS
from scipy.interpolate import interp1d
cv.setNumThreads(1)
class RGB:
    def __init__(self,c,sight):
        self.c=c; self.cam=sight
        self.rng=np.random.default_rng(c['seed']+48993)
        self.phases=np.array(c['phase_camera'])
        self.exposure=np.minimum(1/60,.001*np.array(c['exposure_ms']))
        self.lut=[np.clip(255*c['gain'][j]*np.array(c['wb'][j])[None,:]*(np.arange(256)[:,None]/255.)**c['gamma'][j],0,255).astype('uint8')[:,None,:] for j in range(3)]
    def colour(self,x,j):
        x=cv.LUT(x,self.lut[j])
        return np.clip(x+self.rng.normal(0,1.8,x.shape).astype('int16'),0,255).astype('uint8')
    def at(self,t,state):
        x,R,ball,q=state(t)
        ims=self.cam.read(x,R,ball,ctrl.poses(np.r_[q,ctrl.target(Q,WIDTH)[6]]))
        return [im[v:v+s,u:u+s].copy() for im,(u,v,s) in zip(ims,WINS)]
    def capture(self,t,state):
        # Integrate three shutters via temporal bins shared between views.
        stamp=t+self.phases+.001*self.rng.normal(size=3)*self.c['jitter']
        lo=stamp-self.exposure*.5; hi=stamp+self.exposure*.5
        a,b=min(lo),max(hi)
        disp=np.linalg.norm(state(a)[2]-state(b)[2])
        n=min(13,max(1,int(np.ceil(disp/.007))))
        if n>1:n=max(5,n)
        bins=np.linspace(a,b,n+1)
        w=np.maximum(0,np.minimum(hi[:,None],bins[1:])-np.maximum(lo[:,None],bins[:-1]))/self.exposure[:,None]
        out=[np.zeros((s,s,3),np.float32) for _,_,s in WINS]
        for k,r in enumerate(.5*(bins[1:]+bins[:-1])):
            if not np.any(w[:,k]):continue
            for j,im in enumerate(self.at(r,state)):
                if w[j,k]>0:out[j]+=np.float32(w[j,k])*im
        # Observations are released no earlier than the slowest image in this group.
        lag=.001*(np.array(self.c['camera_ms'])+self.rng.normal(0,2.4,3))
        eta=stamp+lag
        miss=self.rng.random(3)<self.c['drop']
        det=.001*np.interp(self.rng.random(),[0,.1,.5,.9,1],[3,*TIMING['packet_age_ms'],22])
        ready=max(eta[~miss],default=max(eta))+det
        return [self.colour(z.astype('uint8'),j) for j,z in enumerate(out)],stamp,miss,ready
def sample(b):
    b.place_ball(0);seq=[b.state()]
    while b.d.time-b.base<b.cfg['delay']+.64:seq.append(b.advance())
    y=np.stack([np.r_[s['x'],Rot.from_matrix(s['R']).as_rotvec(),s['ball'][:3],s['q']] for s in seq])
    f=interp1d(np.arange(len(seq))*.008,y,axis=0,bounds_error=False,fill_value=(y[0],y[-1]))
    def pose(t):
        v=f(t)
        return v[:3],Rot.from_rotvec(v[3:6]).as_matrix(),v[6:9],v[9:]
    return pose
def trial(i,s,full):
    c=episode(i);b=Bench(c,contact_hz=24000);rgb=RGB(c,s)
    try:
        if not b.grip():return
        st=b.state()
        R=st['R'];x=st['x']
        plate=rgb.at(0,lambda t:(x,R,FACE+[0,0,1.9],st['q']))
        np.savez('frames/grip%d.npz'%i,x=x,R=R,**{'im%d'%j:rgb.colour(im,j) for j,im in enumerate(plate)})
        if not full:return
        pose=sample(b)
        flight=b.impacts[0]-b.base if b.impacts else np.nan
        records=[]
        start=time.perf_counter()
        for k,t in enumerate(np.arange(.018,c['delay']+.55,1/60)):
            ims,ts,miss,ready=rgb.capture(t,pose)
            records.append((ts,miss,ready,[pose(z)[2] for z in ts]))
            for j,img in enumerate(ims):cv.imwrite('frames/%d_%04d_%d.png'%(i,k,j),img[:,:,::-1],[cv.IMWRITE_PNG_COMPRESSION,1])
            if k%120==0:print('render',i,k,round(time.perf_counter()-start,2))
        stamp,miss,ready,pos=map(np.array,zip(*records))
        np.savez('frames/seq%d.npz'%i,stamp=stamp,miss=miss,ready=ready)
        np.savez('frames/labels%d.npz'%i,xyz=pos,release=c['delay'],impact=flight)
        print('complete',i,len(records),flight)
    finally:b.close()
if __name__=='__main__':
    Path('frames').mkdir(exist_ok=True)
    s=Sight()
    try:
        for i in range(int(sys.argv[2]) if len(sys.argv)>2 else 1,49):trial(i,s,i<=int(sys.argv[1]))
    finally:s.close()

