"""Inject identical 125 Hz Lab controller setpoints into GPU servo and compare to Lab joint states."""
import numpy as np,json,torch as t
from arm import Arm
from servo_branch import cal
from pathlib import Path
for band in [1.,.9,.8]:
 f=f'b{band}-wrist-trial-hfirm32-642100-20'
 r=np.load(f+'-support.npz')
 init=np.load(f+'.npz')['initial']
 print('shape',init.shape)
 lag=t.tensor(init[:,9+5:9+6],device='cuda')
 x=[r[str(k)] for k in range(72,96)]
 a=Arm(len(x),'cuda')
 s=a.response;s.factor=band
 s.sample(t.ones_like(lag,dtype=t.bool),lag)
 assert (s.mix.sum(-1)-1.).abs().max()<1.e-5
 n=max(map(len,x))
 src=np.array([np.pad(y,((0,n-len(y)),(0,0)),mode='edge') for y in x])
 inp=t.tensor(src[:,:,22:28],device='cuda',dtype=t.float32)
 pred=[]
 for goal in inp.unbind(1):
    q,v=s.step(goal,a.dq)
    a.dq.copy_(v)
    pred.append(t.cat([q,v],1))
 y=t.stack(pred,1).cpu().numpy()
 diff=(y-src[:,:,9:21])[np.arange(n)[None,:]<np.array(list(map(len,x)))[:,None]]
 for j in [0,6]:
    u=diff[:,j:j+6]
    print(band,j,len(u),np.sqrt(np.mean(u**2)),np.abs(u).max(),np.percentile(np.max(np.abs(u),axis=1),95))
 # Verify no history leak after an asynchronous reset.
 done=t.rand_like(lag)<.5
 a.reset(done)
 assert not s.rel[done[:,0]].any() and not s.delayline[done[:,0]].any()
 assert t.equal(s.rel[~done[:,0]],(q-a.q0)[~done[:,0]]) or (s.rel[~done[:,0]]-(q-a.q0)[~done[:,0]]).abs().max()<1.e-6
