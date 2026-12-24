"""Per-episode replay at the calibrated optics. Mask target is the visible upper rubber only."""
from capture import *
import time,json
from scipy.spatial.transform import Rotation
WINS=[(92,0,240),(64,0,320),(266,0,320)]
def split(i):
    return 'train' if i<1550 else 'val' if i<1700 else 'calib' if i<2120 else 'test' if i<2520 else 'stress' if i<2712 else 'arcs'
def frame_plan(i,n,rng):
    if split(i)=='arcs':
        # sample a continuous second or until physical termination
        return [(k/60,False) for k in range(min(60,int((n-1)*.016*60)))]
    hi=(n-1.1)*.016
    out=[(0.,True)]
    if split(i)=='calib':return out+[(rng.uniform(.1,hi),False)]
    out.extend([(rng.uniform(.005,hi),False),(rng.uniform(.22,.34),False),(rng.uniform(.02,hi),False)])
    return out
def label(mask):
    lines=[]
    for target in (1,2):
        a=(mask==target).astype('uint8')
        paths=cv.findContours(a,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        if not paths:continue
        path=max(paths,key=cv.contourArea)
        if cv.contourArea(path)<6:continue
        # A single polygon with a doubled bridge for disconnected pieces.
        path=cv.approxPolyDP(path,.46,True).reshape(-1,2)
        for z in paths:
            if cv.contourArea(z)<8 or np.array_equal(cv.approxPolyDP(z,.46,True).reshape(-1,2),path):continue
            z=cv.approxPolyDP(z,.46,True).reshape(-1,2)
            if len(z)<3:continue
            u,v=np.unravel_index(np.argmin(((path[:,None,:]-z[None,:,:])**2).sum(2)),(len(path),len(z)))
            b=np.roll(z,-v,0)
            path=np.vstack([path[:u+1],b,b[:1],path[u:]])
        if len(path)<3:continue
        p=(path+.5)/len(mask)
        lines.append(str(target-1)+' '+' '.join(f'{f:.7f}' for f in p.ravel())+'\n')
    return ''.join(lines)
def augment(raw,m,rng,pr,hard):
    s=raw.shape[0]
    # Color transforms on the entire exposure. No class IDs used to color target pixels.
    br,gamma,bal,sat,blur,noise,jx,jy,quality=pr
    lut=np.clip((np.arange(256)/255.)**gamma*(br*rng.uniform(.95,1.05))*255,0,255).astype('uint8')
    im=cv.LUT(raw,lut)
    M=np.diag(bal)@(np.eye(3)*sat+np.outer(np.ones(3),[.299,.587,.114])*(1-sat))
    im=cv.transform(im,M.astype('f'))
    # Soft light sources, vignetting, shadows, LED flicker.
    light=np.full((40,40),1.,np.float32)
    y,x=np.ogrid[-1:1:40j,-1:1:40j]
    light-=rng.uniform(0,.17)*(x*x+y*y)/2
    if rng.random()<.85:
        cx,cy=rng.uniform(-1,1,2)
        light+=rng.uniform(-.45,.45)*np.exp(-((x-cx)**2+(y-cy)**2)/rng.uniform(.1,1.3))
    if rng.random()<.28:light+=rng.uniform(.01,.08)*np.sin(rng.uniform(5,27)*y+rng.uniform(0,6))
    im=np.clip(im*cv.resize(light,(s,s))[:,:,None],0,255).astype('uint8')
    if rng.random()<.32:
        for _ in range(rng.integers(1,6)):
            a,b=rng.integers(0,s,2)
            if np.any(m[max(0,b-19):b+20,max(0,a-19):a+20]):continue
            color=[(237,228,222),(191,54,41),(18,23,28),(160,180,202)][rng.integers(4)]
            cv.ellipse(im,(int(a),int(b)),(int(rng.integers(2,13)),int(rng.integers(2,9))),float(rng.uniform(-80,80)),0,360,color,-1,cv.LINE_AA)
    T=np.float32([[1,0,jx],[0,1,jy]])
    im=cv.warpAffine(im,T,(s,s),borderMode=cv.BORDER_REFLECT_101)
    m=cv.warpAffine(m,T,(s,s),flags=cv.INTER_NEAREST)
    if blur>.28:im=cv.GaussianBlur(im,(7,7),blur)
    if noise>.2:
        v=rng.standard_normal((s,s),dtype=np.float32)*noise
        im=np.clip(im+v[:,:,None],0,255).astype('uint8')
    return im,m,quality
def profile(rng,hard):
    u=rng.uniform
    if hard:
        return rng.choice([u(.52,.78),u(1.23,1.54)]),u(.68,1.5),u(.79,1.23,3),u(.46,1.55),u(.56,1.54),u(3,10),*u(-2.1,2.1,2),int(rng.integers(42,87))
    return u(.75,1.29),u(.79,1.26),u(.85,1.15,3),u(.66,1.33),u(.13,1.08),u(.15,5.9),*u(-.68,.68,2),int(rng.integers(67,99))
def run(worker,num,lo,hi,tag):
    tic=time.monotonic()
    D=dict(np.load('traj.npz'))
    for part in ['train','val','calib','test','stress','arcs']:
        for kind in ['images','labels','masks']:
            Path('data',kind,part).mkdir(parents=True,exist_ok=True)
    with setup() as task,open(f'{tag}-{worker}.jsonl','w') as dst:
        total=0
        for i in range(lo+worker,hi,num):
            part=split(i); g=D['grip'][i];side=int(D['side'][i])
            state=D['state'][i];L=int(D['L'][i])
            rng=np.random.default_rng([78429,i])
            R0=Rotation.random(random_state=rng).as_matrix()
            hard=(part=='stress' or (part=='train' and rng.random()<.09))
            profiles=[profile(rng,hard) for _ in range(3)]
            for k,(tm,empty) in enumerate(frame_plan(i,L,rng)):
                key=f'e{i:04}_{k:03}'
                tick=min(tm/.016,L-1.001);j=int(tick)
                row=state[j].astype(float)*(j+1-tick)+state[j+1]*(tick-j)
                rot=Rotation.from_rotvec(row[12:15]*tm).as_matrix()@R0
                dur=rng.uniform(.001,.014 if not hard else .0165)
                I,M,C,p,B=replay(task,row,g,side,rot,empty)
                if not empty and dur>.003:
                    # Approximate exposure using two additional nearby poses; target at exposure midpoint.
                    pictures=[I]
                    for dt in (-dur/3,dur/3):
                        rr=row.copy();rr[:6]+=dt*(state[j+1,:6]-state[j,:6])/.016
                        rr[6:9]+=dt*row[9:12]+[0,0,-4.905*dt*dt]
                        pictures.append(replay(task,rr,g,side,Rotation.from_rotvec(dt*row[12:15]).as_matrix()@rot,False,False)[0])
                    I={key0:cv.addWeighted(cv.addWeighted(pictures[1][key0],.5,pictures[2][key0],.5,0),2/3,I[key0],1/3,0) for key0 in NAMES}
                active=[]
                for v,name in enumerate(NAMES):
                    x,y,s=WINS[v]
                    full=M[name]
                    if part=='train' and k:
                        x+=int(rng.integers(-20,21))
                        if v:y+=int(rng.integers(0,23))
                    mask=full[y:y+s,x:x+s]
                    m=(mask==91).astype('uint8')+2*(mask==92+side).astype('uint8')
                    src=I[name][y:y+s,x:x+s]
                    im,m,q=augment(src,m,rng,profiles[v],hard)
                    f=key+'_'+str(v)
                    assert cv.imwrite(f'data/images/{part}/{f}.jpg',im[:,:,::-1],[cv.IMWRITE_JPEG_QUALITY,q])
                    assert cv.imwrite(f'data/masks/{part}/{f}.png',m)
                    txt=label(m)
                    Path('data/labels',part,f+'.txt').write_text(txt)
                    active.append([x,y,s,int((m==1).sum()),int((m==2).sum()),float(profiles[v][6]),float(profiles[v][7])])
                    if empty:assert (m==1).sum()==0
                dst.write(json.dumps(dict(id=i,frame=k,key=key,split=part,at=tm,empty=empty,exp=dur,hard=bool(hard),side=side,
                      q=row[:6].tolist(),ball=row[6:9].tolist(),grip=g.tolist(),views=active,p=p.tolist(),B=B.tolist(),cams=C.tolist()))+'\n')
                total+=1
            if (i-lo-worker)%(num*12)==0:
                dst.flush();print('rendered',i,part,total,round(time.monotonic()-tic,2),flush=True)
        print('complete',worker,total,time.monotonic()-tic,flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:5]),sys.argv[5])
