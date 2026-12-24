import numpy as np, json
from pathlib import Path
from identify import datafiles,read
files=list(datafiles())
def pct(ar):return np.round(np.percentile(ar,[10,50,90]),4).tolist()
m=[];lags=[]
for f in Path('../ping-bridge-1214/unified').glob('vision.*/shadow.jsonl'):
 if not (f.parent/'motion.json').exists():continue
 for l in f.read_text().splitlines():
    d=json.loads(l)
    if d['items']:m.append(1000*(d['time']-d['start']-max(it[1] for it in d['items'])))
stats={}
for typ,f in files:
 q,u,v=read(f)
 end=np.flatnonzero(np.max(abs(np.diff(u,axis=0)),1)>1.e-6)
 if len(end)==0:continue
 tail=v[end[-1]+1:]
 if len(tail)>1:lags.append([len(tail)*8,abs(tail).max(),abs(tail[-1]).max()])
stats['packet_age_ms']=pct(m);stats['n']=len(m)
stats['tail']=lags
print('infer',pct(m),len(m),'tails',np.round(lags,5))
for j in range(3):
 p=next(Path('..').glob('stand-vision*/drop01'))
 x=np.load(p/f'box{j}.npy')[:,0,:]
 t=np.load(p/f'time{j}.npy')[:,2]/1000
 a=np.load(p/f'rgb{j}.npy',mmap_mode='r')
 from scipy.special import ndtr
 from scipy.optimize import least_squares
 out=[]
 for k in range(1,len(x)-1):
    if min(x[k-1:k+2,4])<.6:continue
    V=(x[k+1,:2]-x[k-1,:2])/(t[k+1]-t[k-1]);speed=np.linalg.norm(V)
    if not 360<speed<2400 or np.linalg.norm(x[k+1,:2]+x[k-1,:2]-2*x[k,:2])>4:continue
    u,v=x[k,:2]+[[92,0],[64,0],[266,0]][j]
    R=min(x[k,2:4])/2
    if not 4<R<25 or v<2*R:continue
    y,z=np.mgrid[int(v-2*R):int(v+2*R),int(u-2*R):int(u+2*R)]
    im=a[k,y,z,:].mean(-1);bg=(a[k-6,y,z,:].mean(-1)+a[k+6,y,z,:].mean(-1))/2
    if im.max()-np.median(bg)<48:continue
    mask=((y-v)**2+(z-u)**2)<(1.7*R)**2
    yy,xx,back=(g[mask,None] for g in [y-v,z-u,bg])
    grid=np.linspace(-.45,.45,10)[None,:]
    def residual(p):
        du,dv,r,l,blur,white=p
        d=np.sqrt((xx-du-l*grid*V[0]/1000)**2+(yy-dv-l*grid*V[1]/1000)**2)
        return (back+(white-back)*ndtr((r-d)/blur)).mean(1)-im[mask]
    res=least_squares(residual,[0,0,R,6,1,220],bounds=([-5,-5,R*.64,.1,.33,140],[5,5,R*1.35,16.67,3,270]),loss='soft_l1',f_scale=12,max_nfev=18)
    if np.median(abs(res.fun))<18:out.append([k,speed,*res.x,np.median(abs(res.fun))])
 print(j,len(out),pct(np.array(out)[:,5]) if out else '-')
 np.savetxt(f'blur{j}.csv',out,delimiter=',')
 stats[str(j)]=dict(n=len(out),ms=pct(np.array(out)[:,5]) if out else [],delta_ms=pct(np.diff(t)*1000))
Path('timing.json').write_text(json.dumps(stats))
