import os,sys, json
from pathlib import Path
w=Path('../../../winter-20261216').resolve()
sys.path[:0]=[str(w),str(w/'scene')]
from sorbonne_control import control as c
from backends.stand.jog.motion import feedback
import numpy as np
from dataclasses import asdict
guard=c.Guard()
ctl=c.Controller(guard=guard)
for f in sorted(Path('.').glob('branch*.npz')):
 d=np.load(f)
 q=d['q'];v=d['v'];a=d['a']
 prev=feedback(q[0],3);gap=np.array([1.,1.]);fault={};stop={};ref={}
 for i,(p,u) in enumerate(zip(q,v)):
  x=feedback(p,3);vel=np.r_[u,0]
  bad=guard.path(prev,x)
  if bad:fault.setdefault(bad,i)
  gap=np.minimum(gap,guard.inspect(x,.2))
  bad=ctl.braking_path(x,vel)
  if bad:stop.setdefault(bad,i)
  prev=x
 prev=np.zeros(7)
 for i in range(0,len(q)-4,4):
  x=feedback(q[i],3);u=np.r_[(q[i+4]-q[i])/c.DT,0.]
  bad=ctl.check_step(x,prev,u)
  if bad:ref.setdefault(bad,i)
  prev=u
 print(f,'gap',gap,'min',np.degrees(q.min(0)).round(2),'bad',fault,stop,ref)
