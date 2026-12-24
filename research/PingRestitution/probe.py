"""Observe speed profiles for the original PingWarm starts. Simulation only."""
from pathlib import Path
import numpy as np
import torch as t
import sys,json
import fast,warm,arm,stroke
from warm import trial
from inspect_replays import show
t.set_num_threads(2)
def run(label,weights,folder,ec=.729077112667473):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    n=400
    speeds=np.full((1250,n,7),np.nan,np.float32)
    contacts=np.full((11,n),-1,int)
    counter=np.zeros(n,int)
    per_episode=t.zeros(n,6)
    adv=arm.Arm.advance
    step=fast.Fast.step
    index=[0]
    def advance(self,F,ref,command,at,lag):
        j=index[0]; index[0]+=1
        prev_dq=self.dq.clone()
        out=adv(self,F,ref,command,at,lag)
        new=self.dq
        acc=(new-prev_dq).abs().amax(1)/arm.D
        cap=self.limit[:,0]*getattr(arm,'JOINT_ACCEL_SCALE',1.)
        twist=arm.mv(F[2],new)
        tcp=twist[:,:3]+t.cross(twist[:,3:],F[4],dim=1)
        values=t.stack([new.abs().amax(1),acc,acc/cap,tcp.norm(dim=1),twist[:,2].abs(),cap],1)
        per_episode.copy_(t.where((t.from_numpy(counter)<11)[:,None],t.maximum(per_episode,values),per_episode))
        speeds[j,:,1]=command[:,2].numpy()
        speeds[j,:,2]=((out[1][0][:,2]-ref[0][:,2])/arm.D).numpy()
        speeds[j,:,3]=lag[:,0].numpy()*1000
        speeds[j,:,4]=out[0][0][:,2].numpy()*1000
        speeds[j,:,5]=(arm.mv(out[0][2],self.dq)[:,:3]+t.cross(arm.mv(out[0][2],self.dq)[:,3:],out[0][4],dim=1)).norm(dim=1).numpy()
        return out
    def log_step(self,action):
        if not hasattr(self,'hooked'):
            src=self.log_contact
            def contact(plan,now,hit,ts,done):
                k=hit[:,0].numpy()&(counter<11)
                col=np.flatnonzero(k)
                sub=((ts-now)[:,0]>.008).long().numpy()
                contacts[counter[col],col]=index[0]-2+sub[col]
                counter[col]+=1
                counter[done[:,0].numpy()]=1000
                src(plan,now,hit,ts,done)
            self.log_contact=contact; self.hooked=True
        old=fast.bounce
        def bounce(v,u,w,normal,off,pr):
            speeds[index[0]-1,:,0]=(u*normal).sum(1).numpy()
            speeds[index[0]-1,:,6]=(action[:,2].tanh()).numpy()
            return old(v,u,w,normal,off,pr)
        fast.bounce=bounce
        try:return step(self,action)
        finally:fast.bounce=old
    arm.Arm.advance=advance;fast.Fast.step=log_step
    try:
        trial(z=np.random.default_rng(7601).uniform(.44,.5,n),seed=1,coeff=ec,edge=False,log=str(folder/label),weights=weights,inspect=True)
    finally:
        arm.Arm.advance=adv;fast.Fast.step=step
    a=np.load(folder/(label+'.npz'))
    print('MEASURED p50 p95 max joint speed/acc, acc ratio, tcp, z, acc limit', np.round(np.percentile(per_episode.numpy(),[50,95,100],axis=0),4))
    ac=a['contacts']
    ok=contacts>=0
    err=speeds[contacts.clip(min=0),np.arange(n)[None,:],0]-ac[:,:,1].T
    assert np.nanmax(abs(err[ok]))<.0001
    print('TRACE',label,'counts',ok.sum(1))
    times=np.arange(-22,12)
    chunks=speeds[(contacts[:,:,None]+times).clip(0,1249),np.arange(n)[None,:,None],:]
    chunks[~ok]=np.nan
    np.savez_compressed(folder/(label+'-speed.npz'),speed=chunks,times=times*8,contacts=contacts,peaks=per_episode.numpy())
    for idx in [1,2,3,4,5,slice(1,6)]:
        v=chunks[idx].reshape(-1,len(times),7)
        v=v[np.isfinite(v[:,22,0])]
        if len(v)==0:continue
        actual=v[:,12:33,0]
        offset=(actual.argmax(1)-10)*8
        peak=actual.max(1)
        print(idx,'n',len(v),'median actual, peak, delta t p10 p50 p90, command peak, ref peak, tcp peak',
              np.round([np.median(actual[:,10]),np.median(peak),*np.percentile(offset,[10,50,90]),np.median(v[:,:23,1].max(1)),np.median(v[:,:23,2].max(1)),np.median(v[:,12:33,5].max(1))],4))
if __name__=='__main__':run(sys.argv[1],sys.argv[2],'profiles')
