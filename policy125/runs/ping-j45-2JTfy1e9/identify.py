"""Fit the closed-loop response using only motion commands and measured encoders."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from scipy.signal import lfilter
from functools import lru_cache
meta={"train":["dry-stroke-47698b8702884496bf9213e5b638a4b5.json","repeat-182fdd7031fb4554b47af9a57d9f0808.json","repeat-64ef57b0f2764270b0829ea625063550.json","repeat-e0863b6d2ea54da88715bf7a75b502b5.json"],"test":["repeat-67f1714855de4d43aa0122fdfeea455c.json","repeat-ba8dc0a3fee04e5cb3aac54211c92048.json","repeat-bcd8a27197984bc5bd2f172784d59a1a.json"]}
def datafiles():
    base=Path('../ping-bridge-1214')
    for f in meta['train']+meta['test']:
        yield 'fit' if f in meta['train'] else 'held',base/f
    for f in sorted(base.glob('series-*/???-trial-?.json')):
        if json.loads(f.read_text())['summary']['stopped']:yield 'series',f
    for f in sorted(Path('../ping-bridge-1214/unified').glob('vision.*/motion.json')):
        if f.parent.name in {'vision.Iv81PWZJ','vision.UOpGEFIt','vision.ZYT0Px4g'} and json.loads(f.read_text())['summary']['decisions']:yield 'ball',f
@lru_cache(None)
def read(f):
    r=json.loads(f.read_text())['log']
    return tuple(np.asarray([s[k] for s in r]) for k in ('q','goal','dq'))
def sim(u,x0,params):
    w,z,delay=params
    # Servo at 2ms. Linearly interpolate joint commands at execution time.
    dt=.002
    x=np.arange(len(u)*4)*.25-delay-1
    i=np.floor(x).astype(int); frac=(x-i)[:,None]
    uu=np.vstack([x0,u])
    signal=(uu[(i+1).clip(min=0)]*(1-frac)+uu[(i+2).clip(min=0,max=len(u))]*frac)-x0
    # symplectic Euler: q(k+1)=q(k)+dt*(v(k)+dt*a(k))
    p=(w*dt)**2; d=2*z*w*dt
    q=lfilter([p],[1,-(2-d-p),1-d],signal,axis=0)
    xq=np.vstack([np.zeros_like(x0),q])
    v=np.diff(xq,axis=0,prepend=xq[:1])/dt
    return x0+xq[:-1:4],v[:-1:4]
def residual(params):
    data=[]
    for group,f in datafiles_cached:
        if group!='fit':continue
        q,u,v=read(f);pred,dq=sim(u,q[0],params)
        data.extend([(pred-q).ravel(),(.033*(dq-v)).ravel()])
    return np.concatenate(data)*1000
if __name__=='__main__':
    datafiles_cached=list(datafiles())
    sol=least_squares(residual,[25,.9,2],bounds=([8,.2,0],[120,2.,18]))
    print('wn,zeta,delay_steps',sol.x)
    Path('refit.json').write_text(json.dumps(dict(wn=sol.x[0],zeta=sol.x[1],delay_steps=sol.x[2]),indent=2))
    for group,f in datafiles_cached:
        q,u,v=read(f);y,dy=sim(u,q[0],sol.x)
        print(group, f.name[:14],len(q),round(np.sqrt(np.mean((y-q)**2))*1e3,4),round(np.sqrt(np.mean((dy-v)**2))*1e3,4))
