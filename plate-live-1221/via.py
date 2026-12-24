from sorbonne_control import control as c
from backends.stand.servo import Servo,register
from contextlib import closing
from itertools import product
import numpy as np
start=c.HOME.copy();target=c.target(np.load('qwin.npy'),.14)
with closing(c.Guard()) as g:
 print(g.names[-36:])
 ok=[]
 for q4,q5,q6 in product([1.,4.,8.,12.],[-5,-10,-15,-20,-25,-30],[90,115,130,145]):
  m=np.r_[np.radians([87,-65,100,q4,q5,q6]),start[6]]
  if g.path(start,m) or g.path(m,target):continue
  st,sl=np.min([g.inspect(x,.2) for A,B in [(start,m),(m,target)] for x in np.linspace(A,B,151)],axis=0)*1000
  ok.append((round(sl,2),round(st,2),q4,q5,q6))
 print(sorted(ok,reverse=True)[:6])
 for sl,st,a,b,d in sorted(ok,reverse=True)[:2]:
  m=np.radians([87,-65,100,a,b,d])
  for x,y in [(start[:6],m),(m,target[:6])]:
   with closing(Servo()) as s:
    try:s.prepare(x,register(.14),y);print(len(s.goals)*.008)
    except Exception as e: print(repr(e))
