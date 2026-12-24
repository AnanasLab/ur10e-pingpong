import numpy as np,json
from pathlib import Path
from scipy.spatial.transform import Rotation
root=Path(__file__).resolve().parent
p=json.load(open(root/'layout.json'))
R=np.array(json.load(open(root/'cases.json'))['R'])
tip=np.array(p['tip'])*1e3
up=np.array(p['up'])
c0=np.array(p['camera']['T_parent_optical']);c0[:3,3]*=1e3
c1=np.diag([-1,-1,1,1])@c0
K=np.array([[217.146,0,211.946],[0,216.915,120.393],[0,0,1.]])
def mount(deg,lateral=0,depth=0,forward=0):
 c=c1.copy()
 z=c[:3,2]
 axis=np.cross(z,up)
 c[:3,:3]=Rotation.from_rotvec(np.deg2rad(deg)*axis/np.linalg.norm(axis)).as_matrix()@c[:3,:3]
 c[:3,3]+=[lateral,depth,forward]
 return c
def outline(c,xy=(0,0),radius=105,n=720):
 b=tip+R.T@np.r_[xy,np.sqrt(radius**2-np.dot(xy,xy))]
 h=b-c[:3,3];d=np.linalg.norm(h)
 axes=np.linalg.svd(h[None,:])[-1][1:]
 t=np.arange(n)*np.pi*2/n
 xyz=h*(1-(radius/d)**2)+radius*np.sqrt(1-(radius/d)**2)*np.stack((np.cos(t),np.sin(t)),1)@axes
 u=xyz@c[:3,:3]@K.T
 return xyz,u[:,:2]/u[:,2:]
if __name__=='__main__':
 import cv2 as cv
 mesh=[]
 for k,stem,rgb in p['parts']:
  if not k.startswith(('left','right','robotiq')):continue
  raw=(root/(stem+'.msh')).read_bytes();nv,nn,_,nf=np.frombuffer(raw,'<i4',4)
  v=np.frombuffer(raw,'<f4',nv*3,offset=16).reshape((-1,3));f=np.frombuffer(raw,'<i4',nf*3,offset=16+12*(nn+nv)).reshape((-1,3))
  T=np.array(p['T'][k])
  v=1000*(v@T[:3,:3].T+T[:3,3])
  mesh.append((v,f))
 def seen(c):
  xyz,u=outline(c)
  valid=((u>=[-.5,-.5])&(u<[423.5,239.5])).all(1)
  A=xyz.mean(0)
  z=A/np.linalg.norm(A);x=np.cross(z,[0,1,0]);x/=np.linalg.norm(x);y=np.cross(z,x); rot=np.stack((x,y,z),1)
  def plane(v):
   w=v@rot
   return np.round((w[:,:2]/np.maximum(.001,w[:,2:]))*1800+1000).clip(-10000,10000).astype('int32')
  mask=np.zeros((2001,2001),np.uint8)
  for v,f in mesh:
   q=v-c[:3,3]; keep=((q@z>3)&(q@z<np.linalg.norm(A)))[f].all(1)
   pt=plane(q)[f[keep]]
   pt=pt[(pt.min(axis=1)<2000).all(1)&(pt.max(axis=1)>0).all(1)]
   for pol in pt:cv.fillConvexPoly(mask,pol,1)
  pt=plane(xyz);ok=~mask[pt[:,1],pt[:,0]].astype(bool)
  return [*np.round(u.min(0)),*np.round(u.max(0)),*np.round(np.array([ok.mean(),valid.mean(),(ok&valid).mean()])*100,1)]
 print('std',seen(c0))
 for d in (0,10,15,18,20,22,25,30,32):print(d,seen(mount(d)))
 for x in (-60,-40,-20,0,20,40,60):
  for y in (-10,0,20): print(x,y,seen(mount(24,x,y)))
