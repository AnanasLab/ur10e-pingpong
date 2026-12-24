"""Asynchronous RGB replay at fixed camera poses. Truth is used for scoring only."""
import numpy as np, json, csv
from early import startup
from estimator import estimate, calibration, Noise
def evaluate():
    d=dict(np.load('delivered.npz'))
    z=dict(np.load('low.npz'))
    assert np.all(z['seed']==d['seed'])
    calib=calibration()
    noise=Noise(np.hypot(.45,.20),.0015,.0005,.25)
    rows=[]
    for i0 in range(0,len(d['seed']),16):
        seed=int(d['seed'][i0])
        obs=[dict(t=float(d['ts'][i,j]),arrive=float(d['receipt'][i,j]),edge=100,
                  j=j, T=d['T'][i,j].astype('d'),uv=d['xy'][i,j].astype('d'))
             for i in range(i0,i0+16) for j in range(3) if d['ok'][i,j]]
        p=z['xyz'][i0]; v=z['v'][i0]
        z0=np.random.default_rng([874,seed]).uniform(.30,.50)
        eta=(v[2]+np.sqrt(v[2]**2+19.62*(p[2]-.02)))/9.81
        target=p[:2]+v[:2]*eta
        impact=.032+eta
        for name,fn in [('asynchronous',estimate),('early',startup)]:
            preds=[]
            for step in range(5,17):
                now=.016*step
                g=fn(obs,now,calib,noise)
                if g and now+.070<=impact:
                    preds.append([now,np.linalg.norm(g['return_xy']-target)*1000,abs(g['return_time']-impact)*1000])
            now,xy,dt=preds[-1] if preds else (0,np.nan,np.nan)
            rows.append(dict(mode=name,seed=seed,z0=z0,ready=int(bool(preds)),both15=int(xy<=15 and dt<=15),xy_mm=xy,dt_ms=dt,
                first_slack_ms=1000*(impact-.07-preds[0][0]) if preds else np.nan))
    with open('fresh.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    out=[]
    for name in ['asynchronous','early']:
        for lo,hi in [(.30,.50),(.30,.40),(.40,.50),(.30,.35),(.35,.40),(.40,.45),(.45,.50)]:
            r=[x for x in rows if lo<=x['z0']<hi and x['mode']==name]
            q=lambda k:np.round(np.nanpercentile([a[k] for a in r],[50,95]),2).tolist() if any(x['ready'] for x in r) else []
            a=dict(mode=name,lo=lo,hi=hi,n=len(r),ready=sum(x['ready'] for x in r),both15=sum(x['both15'] for x in r),
                xy=q('xy_mm'),time=q('dt_ms'),slack=q('first_slack_ms'))
            out.append(a)
            print(*a.values())
    json.dump(out,open("fresh.json","w"),indent=2)
if __name__=='__main__':evaluate()
