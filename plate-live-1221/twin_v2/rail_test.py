from frames_align import *
from rail_fit import refine
from pure_align import estimate
for tag,k,ims,x,B,T in frames():
 ims[0]=ims[0]*0
 e=estimate(ims,x,B)
 if not e:print(tag,k,'missing');continue
 a,R=e[:2]
 u,M=refine(ims,a,R)
 def ang(p):
  return (B.T@p[:,2]*57.3)[:2].round(2)
 print(tag,k,e[2],ang(R),ang(M),((u-x)*1000).round(2))
