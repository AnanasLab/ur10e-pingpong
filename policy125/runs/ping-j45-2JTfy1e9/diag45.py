"""Log the vertical slew before IK, with neither a change to the command nor feedback."""
from pathlib import Path
import numpy as np, runpy, os, sys, json, arm
p=sys.argv[sys.argv.index('--out')+1]
orig=arm.Arm.goal
logs=[]
def traced(self,q,dq,F,target):
    v=arm.mv(F[2],dq)
    req=(target[:,2]-v[:,2])/arm.D
    logs.append(req.numpy().copy())
    return orig(self,q,dq,F,target)
arm.Arm.goal=traced
runpy.run_path('rally.py',run_name='__main__')
f=np.load(p+'-support.npz')
data=np.load(p+'.npz')
baseline=np.load(p.replace('diag-','')+'.npz')
assert all(np.array_equal(data[k],baseline[k]) for k in data)
r=np.array(logs);lim=arm.st.RISE
stats=[]
for key in f:
    s=f[key]
    hits=np.flatnonzero(s[:,21]>0)
    if len(hits)<11 or data['hits'][3,int(key)-72,0]<10:continue
    ix=slice(hits[5]+1,hits[10]+1)
    dz=r[ix,int(key)]
    v=s[:,8]
    a=np.abs(np.diff(s[:,22:28],n=2,axis=0,prepend=s[:2,22:28]))/.008**2
    before=hits[5:10]-1
    stats.append([np.mean(abs(dz)>lim),np.mean(dz>lim),a[ix,3].max(),np.mean(v[before]),
        np.mean([v[max(0,k-8):k+9].max() for k in before]),np.mean([np.mean(r[k-10:k,int(key)]>lim) for k in before])])
print('RISE',lim,'n',len(stats),'all, up, J4 peak, pre vz, best +/-64ms, up last 80ms')
print(np.median(stats,axis=0))
np.savetxt(p+'-diag.csv',stats,delimiter=',',header='slew,up,J4_peak,vz,best64,slew80',comments='')
