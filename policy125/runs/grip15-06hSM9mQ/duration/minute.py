"""Paired diagnostic rollout. Measure 10, 30 and 60 s with no auto-reset at 10 s."""
from pathlib import Path
import sys,json,hashlib,os
import numpy as np
import torch as t
import stroke, train, minute_env
SEED=394779
LABELS=['nominal','shift','0-1','1-2','2-3','3-4','4-5']
N=2048
@t.no_grad()
def run(path):
    weights=Path(path)
    m=train.net().eval()
    with np.load(weights) as z:m.load_state_dict({k:t.tensor(z[k],device='cuda') for k in z.files})
    batch=train.Batch(N,seed=SEED)
    a0=t.cat([batch.env.grip,batch.env.params,batch.env.body,batch.env.arm.limit],1).cpu().numpy()
    groups=a0[:,11].astype(int)
    active=t.ones((N,1),device='cuda')
    n=active*0
    band=active*0
    score=active*0
    end=active*0
    history=[]
    # Only change the time cap in the evaluation copy. Physical termination is unchanged.
    for i in range(3750):
        _,r,d,h,z,_=batch.step(m(batch.obs)[:,:6])
        flight=active*h
        n+=flight
        band+=flight*(n>5)*(n<=10)*(abs(z-.30)<=.05)
        score+=flight*(abs(z-.30)<=.05)
        end+=(i+1)*active*d
        active*=1-d
        if i+1 in (625,1875,3750):
            history.append(t.cat([active,n,band,score],1).cpu().numpy())
    assert np.isfinite(np.stack(history)).all()
    assert (history[0][:,0]>=history[1][:,0]).all() and (history[1][:,0]>=history[2][:,0]).all()
    f=history[2]
    def stats(mask):
        return dict(n=int(mask.sum()),ten=int((f[mask,1]>=10).sum()),stable=int((f[mask,2]==5).sum()),
            alive=[int(h[mask,0].sum()) for h in history],
            mean_returns=float(f[mask,1].mean()),median_returns=float(np.median(f[mask,1])),
            mean_in_band=float(f[mask,3].mean()))
    rows={name:stats(groups==g) for g,name in enumerate(LABELS)}
    out=dict(weights=weights.name,hash=hashlib.sha256(weights.read_bytes()).hexdigest(),seed=SEED,
        starts_hash=hashlib.sha256(a0.tobytes()).hexdigest(),total=stats(groups>=0),by_group=rows)
    np.savez_compressed(weights.stem+'-minute.npz',initial=a0,history=np.stack(history),failed_step=end.cpu().numpy())
    Path(weights.stem+'-minute.json').write_text(json.dumps(out,indent=2)+'\n')
    print(weights.name,out['starts_hash'],out['total'],flush=True)
    for name,row in rows.items():print(name,row['n'],row['ten'],row['stable'],*row['alive'],flush=True)

if __name__=='__main__':
    train.ARCH='tiny'
    train.Fast=minute_env.Fast
    stroke.configure(6,True)
    t.backends.cuda.matmul.allow_tf32=False
    with t.cuda.stream(t.cuda.Stream()):
        for path in sys.argv[1:]:run(path)
