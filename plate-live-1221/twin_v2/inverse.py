from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from sorbonne.model import fk,last
from scipy.spatial.transform import Rotation
root=Path("twin_v2")
tags=['6126','6200','6313','6352']
def data(tag):
 a=np.load(root/(tag+'.npz'))
 qs=CubicSpline(a['bt'],a['joints'])
 def pose(t):
  f=last(fk(qs(t),int(a['pre'])))['tool0']
  return f[:3,3]+f[:3,:3]@a['off'], f[:3,:3]@a['B']
 out=[]
 for i,r in enumerate(a['records']):
  ti,at=r[:2];h=at-ti
  x,R=pose(at);n=R[:,2]
  p=(r[2:5]+r[8:11])/2+h*(r[5:8]+r[11:14])/2-[0,0,4.905*h*h]
  local=R.T@(p-x)
  def point(t):
   y,B=pose(t);return y+B@np.r_[local[:2],0.]
  u=(point(at+.004)-point(at-.004))/.008
  vi=r[5:8]-[0,0,9.81*h];vo=r[11:14]-[0,0,9.81*h]
  dv=vo-vi
  P=np.eye(3)-np.outer(n,n)
  tang=P@dv;mu=np.linalg.norm(tang)/(dv@n)
  spin=np.cross(n, P@(vi-u)+2.5*tang)/.02
  out.append([vi,vo,u,n,mu,spin,local])
 return out
if __name__=='__main__':
 for tag in tags:
  for i,(vi,vo,u,n,mu,spin,l) in enumerate(data(tag)):
   print(tag,i+1,'muMin',round(mu,3),'spin',spin.round(1),'pos',(l*1000).round(),'n',(n[:2]*57).round(1),'dv',(vo-vi)[:2].round(2))
