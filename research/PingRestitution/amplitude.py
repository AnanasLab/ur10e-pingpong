"""Offline measurement of the vertical stroke of the pad. Run here with the saved replay seeds."""
import json
from pathlib import Path
import numpy as np
import limits
from limits import fast,warm,paired,stroke

def measure(scenario,opts):
    out=Path('amplitude')
    out.mkdir(exist_ok=True)
    data=np.load(Path('replays/raised-mid_joint')/(scenario+'.npz'))
    n=len(data['count'])
    t_hit=np.full((n,11),np.nan)
    active=np.ones(n,bool)
    counts=np.zeros(n,int)
    height=[]
    end=np.zeros(n,int)
    step,face=fast.Fast.step,fast.face
    def trace(env,action):
        if not height:
            src=env.log_contact
            def log(plan,now,hit,ts,done):
                idx=np.flatnonzero(active & hit[:,0].numpy())
                t_hit[idx,counts[idx]]=ts[idx,0].numpy()
                counts[idx]+=1
                stop=active & (done[:,0].numpy() | (counts==11))
                end[stop]=len(height)//2
                active[stop]=False
                src(plan,now,hit,ts,done)
            env.log_contact=log
        def pad(F,G):
            p,n=face(F,G)
            height.append(p[:,2].numpy().copy())
            return p,n
        fast.face=pad
        try:return step(env,action)
        finally:fast.face=face
    fast.Fast.step=trace
    try:
        warm.trial(z=np.random.default_rng(7601).uniform(.44,.50,400),seed=1,
            weights='raised/remote/run/best.npz',log=str(out/scenario),inspect=True,**opts)
    finally:fast.Fast.step=step
    saved=np.load(out/(scenario+'.npz'))
    for k in ['peaks','count','contacts','band']:
        assert np.array_equal(data[k],saved[k],equal_nan=True)
    assert np.allclose(data['first'],t_hit[:,0],equal_nan=True)
    assert np.allclose(data['second'],t_hit[:,1],equal_nan=True)
    assert not active.any()
    z=np.stack([height[0]]+height[1::2],axis=1)*1000
    rows=[]
    span=[]
    for i in range(n):
        seq=z[i,:end[i]+1]
        span.append(np.ptp(seq))
        for j in range(1,min(counts[i]-1,10)):
            a,b,c=t_hit[i,j-1:j+2]/.008
            lo=seq[int(np.ceil((a+b)*.5)):int(np.floor(b))+1].min()
            hi=seq[int(np.ceil(b)):int(np.floor((b+c)*.5))+1].max()
            rows.append([i,j+1,lo,hi,hi-lo,hi-seq[0],seq[0]-lo])
    rows=np.array(rows)
    np.savetxt(out/(scenario+'.csv'),rows,fmt='%.5f',delimiter=',',comments='',header='episode,contact,z_min_mm,z_max_mm,stroke_mm,up_from_zero_mm,down_from_zero_mm')
    def q(x):return np.round(np.percentile(x,[50,95,100]),3).tolist()
    res=dict(n=len(rows),stroke_mm=q(rows[:,4]),up_mm=q(rows[:,5]),down_mm=q(rows[:,6]),episode_span_mm=q(span),contact_normal_m_s=q(data['contacts'][:,1:,1][np.isfinite(data['contacts'][:,1:,1])]),max_row=rows[rows[:,4].argmax()].tolist())
    print(scenario,res)
    return res
if __name__=='__main__':
    limits.configure(limits.cases['mid_joint'])
    result={s:measure(s,kw) for s,kw in paired.scenarios() if s in ['matched','fixed-729']}
    Path('amplitude/results.json').write_text(json.dumps(result,indent=2))
