"""Compare matched rays against a single measured wrist silhouette. All data are simulated."""
from low import *
from eye import cv,O,p
from record import track
import csv
def unit(x):return x/np.maximum(1e-16,np.linalg.norm(x,axis=-1,keepdims=True))
def axes(t):
    tilt=t[:,5:7]
    a=np.c_[-tilt[:,1],tilt[:,0],tilt[:,0]*0]
    l=np.linalg.norm(a,axis=1,keepdims=True)
    return Rot.from_rotvec(a*np.arctan(l)/np.maximum(l,1e-11)).as_matrix()
def closest(A,x,B,y):
    # midpoint of shortest segment between two rays
    d=B-A;c=np.sum(x*y,axis=1,keepdims=True)
    u=(np.sum(d*x,axis=1,keepdims=True)-c*np.sum(d*y,axis=1,keepdims=True))/(1-c*c)
    v=u*c-np.sum(d*y,axis=1,keepdims=True)
    return (A+u*x+B+v*y)*.5
def render_obs(name,data,t,rng):
    c=cams[name];T=np.array(c['T']);o=T[:3,3];C=T[:3,:3]
    pars=c['profiles']['640x480'];K=np.array(pars['K']);D=np.array(pars['D'])
    x0=390 if name=='left' else 20;y0=300
    grid=np.indices((180,200))[::-1].transpose(1,2,0).copy()+[x0,y0]
    xy=cv.undistortPoints(grid.astype(float).reshape(-1,1,2),K,D).reshape(grid.shape)
    rays=unit(np.concatenate([xy,np.ones(xy.shape[:2]+(1,))],2)@C.T)
    solid=np.linalg.norm(np.cross(np.gradient(rays,axis=1),np.gradient(rays,axis=0)),axis=2)
    R=axes(data)
    points=[];vis=[]
    for i,row in enumerate(data):
        b=p+row[1:4];center=p+row[4]*up;n=R[i,:,2]
        h=(center-o)@n/(rays@n)
        rel=(o-center+h[:,:,None]*rays)@R[i]
        blade=(rel[:,:,0]/.076)**2+(rel[:,:,1]/.079)**2<=1
        base=np.full_like(rays,[182,193,205.]);base[blade]=[199,39,53]
        im=np.zeros_like(base)
        for tau in [-.0008,0,.0008]:
            current=p+np.array([np.interp(row[0]+tau,t[:,0],t[:,k]) for k in [1,2,3]])
            d=current-o;pr=rays@d;disc=pr*pr-d@d+.0004
            mask=disc>=0
            dist=pr-np.sqrt(np.maximum(0,disc))
            visible=mask&((~blade)|(h>dist))
            if tau==0:vis.append(np.sum(visible)/np.sum(mask))
            a=base.copy()
            normal=(rays[visible]*dist[visible,None]-d)/.02
            shade=.7+.46*np.maximum(0,normal@[.48,.45,.74])
            a[visible]=np.clip(shade[:,None]*[255,141,19],0,255)
            im+=a/3
        z=cv.GaussianBlur(im.astype('float32'),(5,5),.55)+rng.normal(0,3,im.shape)
        enc=cv.cvtColor(np.clip(z,0,255).astype('uint8'),cv.COLOR_RGB2YUV_YUY2)
        decoded=cv.cvtColor(enc,cv.COLOR_YUV2RGB_YUY2)
        hsv=cv.cvtColor(decoded,cv.COLOR_RGB2HSV)
        mask=cv.inRange(hsv,(9,156,118),(26,255,255))>0
        if np.sum(mask)<90:points.append([np.nan]*3)
        else:points.append(unit(np.sum(rays[mask]*solid[mask,None],axis=0)))
        if i in [0,2,40]:cv.imwrite('side-%s-%d.png'%(c['device']['stream'],i),decoded[:,:,::-1])
    return o,np.array(points),np.array(vis)
def summarize(key,err):
    print(key,'median and p95 mm',np.nanpercentile(np.c_[np.abs(err),np.linalg.norm(err,axis=1)],[50,95],axis=0).round(3),flush=True)
if __name__=='__main__':
    cv.setNumThreads(1)
    t=np.load('demo.npz')['t']
    errs=np.loadtxt('aim-errors.csv',delimiter=',',skiprows=1)
    ts=errs[::4,0]
    data=np.array([np.interp(ts,t[:,0],s) for s in t.T]).T;R=axes(data)
    A=p+data[:,4,None]*up+R@O;gt=p+data[:,1:4]
    refr=gt+np.einsum('nij,nj->ni',R,errs[::4,4:7]*.001)
    wrist=unit(refr-A)
    summarize('wrist_calibrated',1e3*(refr-gt))
    for tag in ['left','right']:
        stream=cams[tag]['device']['stream'];print(tag,stream,len(data))
        B,y,visibility=render_obs(tag,data,t,np.random.default_rng(56))
        pred=closest(A,wrist,B,y)
        print('complete',np.isfinite(pred).all(1).sum(),'min visibility',visibility.min(),'ray angle',np.rad2deg(np.arccos(np.sum(wrist*y,1))).mean())
        summarize('pair '+stream,1e3*(pred-gt))
        np.savetxt('triangulation-'+stream+'.csv',np.c_[ts,1e3*(pred-gt),visibility],delimiter=',',header='t,x_mm,y_mm,z_mm,fraction',comments='')
        for shift in [.004,.008,.016]:
            delayed=np.array([np.interp(ts-shift,t[:,0],t[:,k]) for k in [1,2,3]]).T+p
            ray=unit(y+unit(delayed-B)-unit(gt-B))
            summarize('side skew %.0fms'%(1e3*shift),1e3*(closest(A,wrist,B,ray)-gt))
