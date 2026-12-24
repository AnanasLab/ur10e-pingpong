from pathlib import Path
import json
import numpy as np
from scipy.optimize import nnls
from scipy.signal import savgol_filter
from model import blade,poses
from adapter import feedback
from sorbonne.model import gap
from adapter import Q

root=Path(__file__).resolve().parent
raw=root/'raw'
dt=.008
pos=min(range(256),key=lambda p:abs(1000*gap(poses(feedback(Q,p)))-28.6))
def samples(rows):
    t=np.array([r['t'] for r in rows])
    q=np.array([r['q'] for r in rows])
    u=np.array([r.get('goal',r.get('q_ref')) for r in rows])
    v=np.array([r['dq'] for r in rows])
    return t-t[0],q,u,v

def read():
    strokes={}
    # Subsequent hardware series are held out and processed in independent.py.
    for f in sorted(raw.glob('*.json')):
        d=json.loads(f.read_text())
        if isinstance(d,dict) and d.get('summary',{}).get('hardware') and d['summary']['stopped']:
            strokes[f.name]=samples(d['log'])
    return strokes

def windows(u,q0,k):
    # command issued at sample i affects sample i+1 at the earliest
    return np.vstack([q0,u])[np.maximum(0,np.arange(len(u))[:,None]-np.arange(k))]
def fit(data,k=40):
    xx=[];yy=[]
    for t,q,u,v in data:
        U=windows(u,q[0],k)
        xx.extend([(U-u[:,None,:]),np.diff(U,axis=0)*5])
        yy.extend([q-u,v[1:]*dt*5])
    X=np.concatenate(xx).transpose(0,2,1).reshape(-1,k)
    Y=np.concatenate(yy).ravel()
    # positive, unit DC gain; weak penalty on adjacent differences
    w=nnls(np.vstack([X,np.ones(k),.008*np.diff(np.eye(k),axis=0)]),np.r_[Y,1.,np.zeros(k-1)])[0]
    return w/w.sum()

def predict(data,w):
    t,q,u,v=data
    z=np.einsum('ijk,j->ik', windows(u,q[0],len(w)),w)
    return z,np.diff(z,axis=0,prepend=z[:1])/dt

def zvals(q,v):
    b=[blade(poses(feedback(a,pos))) for a in q]
    return np.array([p[2] for p,R,J in b]),np.array([J[2]@u for (p,R,J),u in zip(b,v)])
def rms(z):return float(np.mean(z**2)**.5)
def evaluate(data,w):
    t,q,u,v=data
    z,dz=zvals(q,v)
    U,V=predict(data,w)
    y,dy=zvals(U,V)
    _,ref=zvals(u,np.diff(u,axis=0,prepend=q[:1])/dt)
    use=t>=.25
    at=.25+.33115
    az=savgol_filter(dz,7,2,deriv=1,delta=dt)
    return dict(z_rmse_mm=rms((z-y)[use])*1000,vz_rmse_mm_s=rms((dz-dy)[use])*1000,
          peak_mm_s=dz.max()*1000,peak_model_mm_s=dy.max()*1000,tracking_delay_peak_ms=int(dz.argmax()-ref.argmax())*8,
          at_hit_mm_s=np.interp(at,t,dz)*1000,at_hit_model_mm_s=np.interp(at,t,dy)*1000,
          swing_mm=np.ptp(z)*1000,peak_accel_m_s2=az.max(),peak_ref=ref.max()*1000)
def jog(w,legacy):
    vals=[]
    for f in sorted((raw/'checks').glob('*.jsonl')):
        rows=[json.loads(line) for line in f.read_text().splitlines()]
        if not rows or 'q_ref' not in rows[0] or 'dq' not in rows[0]:continue
        d=samples(rows)
        t,q,u,v=d
        keep=(np.diff(t,prepend=0)>.00799)&(np.diff(t,prepend=0)<.00801)
        keep=np.convolve((~keep).astype(int),np.ones(len(w)),mode='full')[:len(t)]==0
        keep&=np.max(abs(v),axis=1)>.01
        if keep.sum()<10:continue
        err=[]
        for weights in [w,legacy]:
            a,b=predict(d,weights)
            err.append(dict(q_mrad=1000*rms((a-q)[keep]),v_mrad_s=1000*rms((b-v)[keep])))
        vals.append(dict(name=f.name,n=int(keep.sum()),tcp_peak=1000*max(r['speed'] for r in rows),fit=err[0],prior=err[1]))
    return vals
if __name__=='__main__':
    strokes=read()
    # Keep the original two repeats, dry stroke and one more recording in fit.
    train=[f for f in strokes if f.startswith(('dry-stroke-','repeat-182f','repeat-64ef','repeat-e086'))]
    test=[f for f in strokes if f not in train]
    w=fit([strokes[f] for f in train])
    legacy=np.eye(len(w))[8]
    lag=w@np.arange(1,len(w)+1)*8
    data=dict(train=train,test=test,weights=w.tolist(),dt=dt,group_ms=lag,
              quantile_ms=(8*(np.searchsorted(np.cumsum(w),[.1,.5,.9])+1)).tolist(),
              fitted={k:evaluate(d,w) for k,d in strokes.items()},
              legacy={k:evaluate(strokes[k],legacy) for k in test},jog=jog(w,legacy))
    print('delay',lag,data['quantile_ms'],np.round(w,4))
    for group in ('fitted','legacy'):
        print(group,{k:round(float(np.mean([data[group][f][k] for f in test])),3) for k in data[group][test[0]]})
    print('jog',len(data['jog']),[round(float(np.median([r[g]['v_mrad_s'] for r in data['jog']])),2) for g in ['fit','prior']])
    (root/'identification.json').write_text(json.dumps(data,indent=2))
    (root/'sim'/'drive.json').write_text(json.dumps(dict(weights=w.tolist(),dt=dt)))
