from eye import *
import eye
from learn import inspect_frames,optics
from multiprocessing import Pool
import csv,struct
def track(rgb,ray,O):
    # Color threshold on decoded RGB only. Largest candidate selected in full field.
    hsv=cv.cvtColor(rgb,cv.COLOR_RGB2HSV)
    mask=cv.inRange(hsv,(9,156,118),(26,255,255))
    count,lab,stats,_=cv.connectedComponentsWithStats(mask,8)
    if count<2:return None
    i=1+np.argmax(stats[1:,4])
    if stats[i,4]<120:return None
    sel=lab==i
    area=pixel[sel];u=(ray[sel]*area[:,None]).sum(0)
    s=area.sum()/(2*np.pi)
    return O+.02*u/(np.linalg.norm(u)*np.sqrt(s*(2-s)))
def frame(center,z,rgb):
    c=center-O
    a=c@eye.C
    x,y=np.rint([212,120]+217*a[:2]/a[2]).astype(int)
    lx=max(0,x-32);rx=min(424,x+32);ly=max(0,y-32);ry=min(240,y+32)
    xy=np.s_[ly:ry,lx:rx]
    rays=eye.directions[xy]
    v=rays@c
    disc=v*v+.02**2-c@c
    d=v-np.sqrt(np.maximum(disc,0))
    visible=(disc>=0)&(d<z[xy])
    out=rgb.copy()
    n=(rays[visible]*d[visible,None]-c)/.02
    diffuse=.69+.43*np.maximum(0,n@[.48,.45,.74])+.1*np.maximum(0,-np.sum(n*rays[visible],axis=1))
    spec=np.maximum(0,n@[.44,.76,.475])**32
    out[xy][visible]=np.clip(diffuse[:,None]*[255,141,19]+spec[:,None]*60,0,255)
    yy,xx=np.where(visible)
    packed=bytearray()
    if len(xx):
        packed.extend(struct.pack('BB',ly+yy.min(),len(np.unique(yy))))
        for j in np.unique(yy):
            g=xx[yy==j];packed.extend(struct.pack('<HB',int(lx+g[0]),int(g[-1]-g[0]+1)))
    else:packed.extend(bytes([0,0]))
    return out,packed
def record(job):
    name,ep=job
    set_optics(name=='aim');optics(name)
    f=np.load(ep+'.npz');t=f['t']
    a=np.arange(0,t[-1,0]+1e-7,1/60)
    data=np.array([np.interp(a,t[:,0],s) for s in t.T]).T
    exact=inspect_frames(data)
    loc,R,_=fk(f['q'],off)
    centers=np.einsum('ni,nij->nj',p+t[:,1:4]-loc,R@r.T)
    rgb=cv.imread(name+'.png')[:,:,::-1].copy()
    bg=np.load(name+'.npz')['depth']
    frames=bytearray()
    errors=[];rng=np.random.default_rng(1412)
    cv.setNumThreads(1)
    if ep=='demo':
        # One-point calibration on a separate stationary synthetic sequence.
        ref=np.array([0.,0.,.02])
        still=frame(ref,bg,rgb)[0]
        calibration=[]
        for _ in range(40):
            b=cv.GaussianBlur(still.astype('float32'),(5,5),.55)+rng.normal(0,3,rgb.shape)
            enc=cv.cvtColor(np.clip(b,0,255).astype('uint8'),cv.COLOR_RGB2YUV_YUY2)
            obs=track(cv.cvtColor(enc,cv.COLOR_YUV2RGB_YUY2),eye.directions,O)
            calibration.append(.02/np.linalg.norm(ref-O)-.02/np.linalg.norm(obs-O))
        bias=np.median(calibration)
        print(name,'static diameter correction px',2*217*bias,flush=True)
    for i,clock in enumerate(a):
        def at(tm):
            j=np.clip(tm/.004,0,len(t)-1);k=int(j)
            return centers[k]+(j-k)*(centers[min(k+1,len(t)-1)]-centers[k])
        bb=at(clock)
        out,packed=frame(bb,bg,rgb)
        frames.extend(packed)
        if ep!='demo':continue
        # Approximate 2 ms exposure with 3 samples, 0.55 pixel Gaussian blur, sensor noise + YUY2.
        stack=np.mean([out,frame(at(clock-.0008),bg,rgb)[0],frame(at(clock+.0008),bg,rgb)[0]],axis=0)
        noisy=cv.GaussianBlur(stack.astype('float32'),(5,5),.55)+rng.normal(0,3,rgb.shape)
        im=np.clip(np.rint(noisy),0,255).astype('uint8')
        dec=cv.cvtColor(cv.cvtColor(im,cv.COLOR_RGB2YUV_YUY2),cv.COLOR_YUV2RGB_YUY2)
        pos=track(dec,eye.directions,O)
        if pos is None:errors.append([clock]+[np.nan]*6)
        else:
            fixed=O+(pos-O)/(1+bias*np.linalg.norm(pos-O)/.02)
            errors.append([clock,*((pos-bb)*1000),*((fixed-bb)*1000)])
    Path(name+'-'+ep+'.bin').write_bytes(frames)
    if ep=='demo':
        er=np.array(errors);err=np.abs(er[:,1:])
        np.savetxt(name+'-errors.csv',er,delimiter=',',header='t,x_mm,y_mm,z_mm,xc_mm,yc_mm,zc_mm',comments='')
        print(name,len(er),'missing',np.isnan(err[:,0]).sum(),'RGB median abs and p95',np.nanpercentile(err,[50,95],axis=0),'visible',np.min(exact[:,4]/exact[:,3]),'clipped',exact[:,5].sum(),flush=True)
def grid():
    t=[]
    for radial in np.arange(0,.074,.005).tolist()+[.073]:
        for z in np.arange(0,.141,.005):
            phis=np.arange(72)*np.pi/36 if radial else [0.]
            t.extend([[0,radial*np.sin(a),radial*np.cos(a),.02+z]+[0]*6 for a in phis])
    t=np.array(t)
    for name in ['stock','aim']:
        optics(name)
        o=inspect_frames(t)
        ratio=o[:,4]/np.maximum(o[:,3],1)
        for h in [.09,.12,.14]:
            s=t[:,3]<=h+.0200001
            print(name,h,s.sum(),np.sum(o[s,5]),ratio[s].min(),np.sum(ratio[s]<1),flush=True)
        np.savez_compressed(name+'-grid.npz',xyz=t[:,1:4],actual=o)
if __name__=='__main__':
    grid()
    with Pool(4) as pool:pool.map(record,list(itertools.product(['stock','aim'],['demo','flat','loss'])))
