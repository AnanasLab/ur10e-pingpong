import os,sys, json
from pathlib import Path
w=Path('../../../winter-20261216').resolve()
sys.path[:0]=[str(w),str(w/'scene')]
from sorbonne_control import control as c
from backends.stand.jog.motion import feedback
import numpy as np
from dataclasses import asdict
guard=c.Guard()
result=dict(profile=asdict(c.PROFILE),min=c.MIN[:6].tolist(),max=c.MAX[:6].tolist())
for name in ['approach','series']:
 r=np.load('ur07/4/'+name+'.npy'); q=r[:,1:7];v=r[:,7:13]
 u=np.diff(v,axis=0)/np.diff(r[:,0])[:,None]
 bad=(q<c.MIN[:6])|(q>c.MAX[:6])
 def examine(i):
  x=feedback(q[i],3)
  return guard.path(x,x)
 rec=dict(n=len(r),dt=np.unique(np.diff(r[:,0]).round(6)).tolist(),min=np.rad2deg(q.min(0)).round(4).tolist(),max=np.rad2deg(q.max(0)).round(4).tolist(),bad=bad.sum(0).tolist(),nBad=int(np.any(bad,axis=1).sum()),peak=np.abs(u).max(0).round(5).tolist(),accBad=(abs(u)>c.ACC[:6]+1e-8).sum(0).tolist(),v=np.abs(v).max(),tcp=r[:,13].max(),guard=[examine(i) for i in [0,len(r)//2,-1]])
 result[name]=rec
 print(name,rec)
Path('winter_check.json').write_text(json.dumps(result,indent=2))
