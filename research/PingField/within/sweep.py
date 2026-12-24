"""Batch counterfactual. Same weights, random draws, arm geometry and response. No robot IO."""
import time, torch as t, numpy as np, json
from matrix import profiles,G,repeat
import train,stroke
train.ARCH='tiny'
stroke.configure(3,True)
stroke.LEAD=.115
t.backends.cuda.matmul.allow_tf32=False
@t.no_grad()
def main():
    n0=1024
    n=n0*G
    model=train.net().eval()
    with np.load('selected.npz') as file:
        model.load_state_dict({k:t.tensor(file[k],device='cuda') for k in file.files})
    batch=train.Batch(n,seed=411102)
    env=batch.env
    for v in (env.body,env.params,env.grip):
        v.copy_(repeat(v))
    env.grip.zero_()
    env.grip[:,5]=1.
    env.params[:,0]=.729
    env.params[:,3]=0
    env.body[:,:2]*=.4
    env.body[:,3:5]*=.37
    x=batch.obs
    count=t.zeros(n,1,device='cuda')
    alive=t.ones_like(count)
    peak=t.zeros(n,8,device='cuda')
    heights=t.zeros(n,11,device='cuda')
    up=t.zeros_like(heights)
    end=t.zeros_like(count)
    track=t.zeros_like(count)
    for i in range(430):
        x,r,d,h,z,g=batch.step(model(x)[:,:6])
        peak=t.maximum(peak,alive*env.diag)
        valid=(peak[:,3:4]<=.075)&(peak[:,7:8]<=.030)
        track+=alive*h*valid
        fresh=alive*h
        count+=fresh
        heights.scatter_add_(1,count.long().clamp(max=10),fresh*z)
        up.scatter_add_(1,count.long().clamp(max=10),fresh*env.uptick)
        end+=alive
        alive*=((1.-d)*(count<10))
    assert t.isfinite(peak).all()
    f=lambda a:a.cpu().numpy().reshape(G,n0,-1)
    H,Z,V,L,M=map(f,(count,heights,up,peak,track))
    np.savez_compressed('sweep.npz',hits=H,z=Z,up=V,peaks=L,before_envelope=M)
    assert all(np.array_equal(a[0],a[-1]) for a in [H,Z,V,L,M])
    print('paired control verified')
    out=[]
    for i,(label,ref,scale,acc) in enumerate(profiles):
        c=H[i,:,0]
        z=Z[i];v=V[i];l=L[i]
        med=lambda x:round(float(np.median(x)),4)
        record=dict(label=label,n=n0,ref=ref,ik=scale,acc=acc,
                    hits=c.mean().item(),before_envelope=M[i].mean().item(),ten=int((c>=10).sum()),
                    stable=int(((c>=10)&(np.abs(z[:,6:11]-.30)<=.05).all(1)).sum()),
                    height2=med(z[:,2]),up1=med(v[:,1]),up2=med(v[:,2]),
                    peaks=np.percentile(l,95,axis=0).tolist(),
                    incompatible=(l>np.array([.097,.21,.0035,.075,.030,.05,1,.03])).sum(0).tolist())
        out.append(record)
        print(label,round(record['hits'],2),round(record['before_envelope'],2),record['ten'],record['stable'],record['height2'],record['up1'],record['up2'],record['incompatible'][:5])
    with open('results.json','w') as f:json.dump(out,f,indent=2)
with t.cuda.stream(t.cuda.Stream()):main()
