"""Factory transforms from arm_model.json. SI. Fully offline."""
import json, itertools
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
root=Path(__file__).parent
M=json.loads((root/'arm_model.json').read_text())
cams=json.loads((root/'cameras.json').read_text())
for item in M['attachments']:
    if item['name'].endswith('_finger_pad'):item['size']=[.027,.065,.0075]
N=M['bodies'];home=np.array(M['home'])
PRE=180; jaw=M['pre_angles'][PRE]
ctr=np.array([.001741886,-.006,.360])
tcp=np.array([0.,0.,.2405])
up=np.array([0.,0.,1.])
resolution=np.array([.20,.20,.20])
old=np.array(json.loads((root/'old.json').read_text()))
def T(r=None,v=None):
    a=np.eye(4)
    if r is not None:a[:3,:3]=r
    if v is not None:a[:3,3]=v
    return a
def frame(b):return T(Rot.from_quat(b['q']).as_matrix(),b['p'])
def frames(q,angle=jaw):
    f={}
    for b in N:
        A=frame(b)
        if 'axis' in b:
            x=q[b['index']] if 'index' in b else angle*b['ratio']
            A=A@T(Rot.from_rotvec(x*np.array(b['axis'])).as_matrix())
        f[b['name']]=f.get(b['parent'],np.eye(4))@A
    return f
pre=np.stack([frame(b) for b in N[:8]])
axes=np.array([b['axis'] for b in N[1:7]])
lim=np.array([b['limits'] for b in N[1:7]])
def orient(az):
    az=np.deg2rad(np.atleast_1d(az))
    z=np.stack([np.sin(az),-np.cos(az),np.zeros(len(az))],1)
    y=-np.broadcast_to(up,z.shape)
    return np.stack([np.cross(y,z),y,z],axis=2)
def fk(q,off=ctr):
    q=np.atleast_2d(q);n=len(q)
    r=pre[0,:3,:3]; v=pre[0,:3,3]
    rotations=Rot.from_rotvec((q[:,:,None]*axes).reshape(-1,3)).as_matrix().reshape(n,6,3,3)
    J=np.empty((n,6,6))
    for j in range(6):
        v=v+r@pre[j+1,:3,3]
        r=r@pre[j+1,:3,:3]
        J[:,j,:3]=v
        J[:,j,3:]=r@axes[j]
        r=r@rotations[:,j]
    v=v+r@(pre[7,:3,3]+pre[7,:3,:3]@off)
    J[:,:,:3]=np.cross(J[:,:,3:],v[:,None,:]-J[:,:,:3])
    return v,r@pre[7,:3,:3],J.transpose(0,2,1)
def ik(pos,rot,q,off=ctr,steps=9):
    pos,rot,q=np.atleast_2d(pos),np.asarray(rot),np.atleast_2d(q).copy()
    n=max(len(pos),len(q),1 if rot.ndim==2 else len(rot))
    q=np.broadcast_to(q,(n,6)).copy()
    pos=np.broadcast_to(pos,(n,3));rot=np.broadcast_to(rot,(n,3,3))
    ix=np.arange(n)
    for k in range(steps):
        v,r,J=fk(q[ix],off)
        e=np.c_[pos[ix]-v,Rot.from_matrix(rot[ix]@r.transpose(0,2,1)).as_rotvec()]
        bad=(abs(e).max(1)>2e-7)
        ix=ix[bad]
        if len(ix)==0:break
        j=J[bad];jt=j.swapaxes(1,2)
        step=(np.linalg.solve(jt@j+1.e-7*np.eye(6),jt@e[bad,:,None]))[:,:,0]
        q[ix]+=step/np.maximum(abs(step).max(1,keepdims=True)/.36,1.)
    v,r,J=fk(q,off)
    good=(np.max(abs(v-pos),1)<.000003)&(np.max(abs(r-rot),(1,2))<.000003)&(q>lim[:,0]+.03).all(1)&(q<lim[:,1]-.03).all(1)
    return q,J,good
def gap(q):
    a,b=q[:,3]+np.pi/2,q[:,4]
    x,y,z=-117*np.sin(b),135+117*np.cos(b),120
    u=x*np.cos(a)+z*np.sin(a)
    w=571-x*np.sin(a)+z*np.cos(a)
    return np.sqrt(u*u+y*y+(w-np.clip(w,0,571))**2)-120
def score(q,J):
    inv=np.linalg.inv(J+1.e-13*np.eye(6))
    xy=np.linalg.norm(inv[:,:,:2],axis=2).max(1)
    z=abs(inv[:,:,2]).max(1)
    w=np.linalg.norm(inv[:,:,3:5],axis=2).max(1)
    xyz=np.linalg.norm(inv[:,:,:3],axis=2).max(1)
    return np.column_stack([.75/xy,.75/z,.75/w,.75/xyz,gap(q),np.linalg.svd(J,compute_uv=False)[:,-1]])
if __name__=='__main__':
    a=frames(home)['tool0'];print(fk(home)[0]-a[:3,3]-a[:3,:3]@ctr)
    print('old',fk(old,tcp)[0],score(old[None],fk(old,tcp)[2]))
    for deg in range(-90,91,15):
        q,J,ok=ik([0,-.8,.34],orient(deg),home,steps=22)
        print(deg,ok,np.round(np.degrees(q),1),np.round(score(q,J),3))
