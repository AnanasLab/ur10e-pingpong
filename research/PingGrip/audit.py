"""Re-evaluate the holdout and paired counterfactuals, without updating weights."""
import torch as t
import json, hashlib
import numpy as np
from pathlib import Path
import train, stroke, audit_env, minute
N=8192
SEED=910027
@t.no_grad()
def trial(path,kind):
    weights=Path(path)
    model=train.net().eval()
    with np.load(weights) as arr:
        model.load_state_dict({k:t.tensor(arr[k],device='cuda') for k in arr.files})
    b=train.Batch(N,seed=SEED)
    g=b.env.grip
    a0=t.cat([g,b.env.params,b.env.body,b.env.arm.limit],1).cpu().numpy()
    if kind=='no_shift':
        g[:,:3]-=g[:,8:11]
        g[:,8:11]=0
    elif kind=='no_tilt':
        # Keep the roll around the normal and handle translation. Recompute the centre.
        a=t.deg2rad(g[:,7])
        g[:,3:6]=t.tensor([0.,0.,1.],device='cuda')
        g[:,6]=0
        g[:,:3]=g[:,8:11]
        g[:,0]-=.129*t.sin(a)
        g[:,1]+=.129*(t.cos(a)-1)
    elif kind=='no_twist':
        # Same tilt about the original local axis. Rotate nominal +v onto the face.
        nx,ny,nz=g[:,3:6].unbind(1)
        v=t.stack([-nx*ny/(1+nz),1-ny*ny/(1+nz),-ny],1)
        g[:,7]=0
        g[:,:3]=g[:,8:11]+.129*v+.006*g[:,3:6]-t.tensor([0.,.129,.006],device='cuda')
    else:assert kind=='observed'
    active=t.ones((N,1),device='cuda')
    count=active*0; good=active*0; reason=active*0; end=active*0
    for i in range(625):
        _,_,done,f,h,_,code=b.step(model(b.obs)[:,:6])
        cur=f*active
        count+=cur
        good+=cur*(count>5)*(abs(h-.3)<=.05)
        reason+=active*done*code*(count<10)
        end+=active*(i+1)*(done.bool()|(count>=10))
        active*=(1-done)*(count<10)
    res=t.cat([count,good,reason,end],1).cpu().numpy()
    assert np.isfinite(res).all() and np.all(res[:,3]>0)
    print(path,kind,'ge10',int((res[:,0]==10).sum()),'stable',int((res[:,1]==5).sum()),'failures by cause',np.unique(res[:,2],return_counts=True),flush=True)
    return a0,res
if __name__=='__main__':
    train.ARCH='tiny'
    stroke.configure(6,True)
    t.backends.cuda.matmul.allow_tf32=False
    with t.cuda.stream(t.cuda.Stream()):
        train.Fast=audit_env.Fast
        start,prior=trial('initial.npz','observed')
        data=dict(initial=start,prior=prior,seed=SEED)
        for key in ('observed','no_shift','no_tilt','no_twist'):
            x,data[key]=trial('final.npz',key)
            assert np.array_equal(start,x)
        data['sha256']=hashlib.sha256(Path('final.npz').read_bytes()).hexdigest()
        np.savez_compressed('paired.npz',**data)
        train.Fast=minute.minute_env.Fast
        minute.run('final.npz')

