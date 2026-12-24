"""Project UR telemetry and queued commands onto the expected racket state."""
import sys
sys.path.insert(0,'common')
from rig import configure,ZERO,ctrl
from drive import tool,jac
from forecast_flight import packet
from types import SimpleNamespace
import numpy as np
from pathlib import Path
import csv
def racket(q,v):
    obj=SimpleNamespace(frames=ctrl.poses(ctrl.target(q,.0285)))
    return np.r_[tool(obj)-ZERO,(jac(obj)@v)[:3],-obj.frames['tool0'][:3,1]]
def policy_input(rays,now,telemetry,pending,lag=.070):
    # Input pending is the chronological list of earlier targets still to execute.
    # Decision phase 2 ms, first servo boundary 6 ms later.
    from timed import forward
    q,dq=telemetry
    tlag=.006+.008*max(0,round((lag-.006)/.008))
    n=round((tlag-.006)/.008)
    if len(pending)<n:raise ValueError('Missing queued targets, pad with the current q on reset')
    q1,v1=forward(q+.006*dq,dq,pending[:n])
    arm=racket(q1,v1)
    ball=packet(rays,now,tlag)
    if ball is None:return {'arm':arm,'valid':False,'action_time':now+tlag}
    return {'arm':arm,'valid':True,'action_time':now+tlag,'ball':np.r_[ball['position'],ball['velocity']],
            'relative_position':ball['position']-arm[:3],'intercept':np.r_[ball['return_xy'],ball['return_time']-now-tlag],
            'age':ball['age'],'counts':ball['counts'],'residual_m':ball['residual_m']}
def run():
    configure()
    errors=[];ids=[]
    for i in range(48):
        with np.load('../PingThree/three/%d.npz'%i) as d:
            a=d['a'];m=d['applied'];u=d['issued'];tm=d['telemetry'];f=d['forecast_q']
        ks=np.flatnonzero((m[:,1]>=0)&(np.diff(m[:,1],prepend=-1)>0))
        # Take every fourth applied target, separately within each run.
        for k in ks[::4]:
            ix=np.searchsorted(u[:,0],m[k,1]);assert tm[ix,0]==m[k,1]
            actual=a[k,7:10]; velocity=(a[k,7:10]-a[k-1,7:10])/.008
            now=racket(tm[ix,1:7],tm[ix,7:])
            pred=racket(f[ix,1:7],f[ix,7:])
            if len(ids)<4 or ix%20==0:
                queued=u[max(ix-8,0):ix,2:]
                queued=np.vstack([np.tile(tm[0,1:7],(8-len(queued),1)),queued])
                test=policy_input(np.empty((0,9)),tm[ix,0]*.001,(tm[ix,1:7],tm[ix,7:]),queued)
                np.testing.assert_allclose(test['arm'],pred,atol=1e-7)
            errors.append([i,k,ix,*[1000*np.linalg.norm(x-y) for x,y in [(actual,now[:3]),(actual,pred[:3]),(velocity,now[3:6]),(velocity,pred[3:6])]]])
            ids.append(i)
    np.savetxt('racket.csv',errors,header='id,applied_idx,issued_idx,current_pos_mm,forecast_pos_mm,current_vel_mm_s,forecast_vel_mm_s',fmt=['%d']*3+['%.6f']*4,delimiter=',',comments='')
    print(len(errors),np.percentile(np.array(errors)[:,3:],[50,95],axis=0))
if __name__=='__main__':run()
