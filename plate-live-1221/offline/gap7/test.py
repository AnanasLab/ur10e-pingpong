import sys
sys.path.insert(0,'vision49_live')
import numpy as np
from forecast49 import Ballistic
for arc,above,expected in [(False,False,1),(True,False,1),(True,True,2)]:
 b=Ballistic(np.zeros(3),np.zeros(3))
 b.start=.3;b.flight=1
 b.plan=(np.zeros(3),np.array([0,0,-2.]),.96,1.,np.zeros(2),2.)
 for i in range(-2,6):
  t=1+i/60
  h=(abs(i) if arc else -i)*.028
  u=np.array([1.,0,h]);u/=np.linalg.norm(u)
  pt=np.array([.01,0,.18 if above else -.08])
  b.push([(t,2,np.zeros(3),u)],(t,pt,True) if i==5 else None)
 assert b.flight==expected
print('fall, lost stereo, confirmed rebound passed')
for z,expected in [([.08,.04,0.,.04,.08,.12],True),([.08,.04,0.,-.12,-.16,-.20],False)]:
 q=list(zip([-.05,-.034,-.018,.033,.05,.067],z))
 assert (Ballistic.turn_across_gap(q,0.) is not None)==expected
 assert Ballistic.turn_across_gap(q,.25) is None
