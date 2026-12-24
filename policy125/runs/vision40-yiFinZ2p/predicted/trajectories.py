"""Generate independent episodes, no RGB access or retraining of the policy."""
import torch as t, numpy as np
import train,stroke,hashlib
from pathlib import Path
train.ARCH='tiny'
stroke.configure(6,True)
t.backends.cuda.matmul.allow_tf32=False
assert hashlib.sha256(Path("policy.npz").read_bytes()).hexdigest()=="577a4abd872c4abbf8a26cf3a5c8b1d0d329372b93a1f3b98d3245b4caba0c85"
N=3200
with t.no_grad(), t.cuda.stream(t.cuda.Stream()):
    m=train.net().eval()
    with np.load('policy.npz') as z:m.load_state_dict({k:t.tensor(z[k],device='cuda') for k in z.files})
    b=train.Batch(N,seed=265199)
    e=b.env
    grip=e.grip.cpu().numpy().copy()
    params=e.params.cpu().numpy().copy()
    acc=e.arm.limit.cpu().numpy().copy()
    rng=np.random.default_rng(65717)
    side=(rng.random(N)<.5).astype(int)
    # Step n is at n*16ms, before any reset at the terminating transition.
    traj=[]; live=t.ones(N,1,device='cuda')
    for j in range(310):
        x=t.cat([e.arm.q,e.body,live],1)
        _,_,done,*_=b.step(m(b.obs)[:,:6])
        traj.append(x)
        live=live*(1-done)
    series=t.stack(traj,1).cpu().numpy()
    lengths=series[:,:,-1].sum(1).astype(int)
    assert np.isfinite(series).all() and lengths.min()>6
    np.savez_compressed('traj.npz',state=series[:,:,:-1],grip=grip,params=params,acc=acc,side=side,L=lengths)
    print('policy',N,series.shape,np.percentile(lengths,[0,10,50,90,100]),side.sum(),np.bincount(grip[:,11].astype(int)))
from ultralytics import YOLO
net=YOLO('yolo11n-seg.yaml').load('ball_init.pt')
print('ready',net.task)
