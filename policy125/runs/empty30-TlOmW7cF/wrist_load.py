from compare_inertia import *
from scipy import signal
import json
from pathlib import Path
from scipy.spatial.transform import Rotation
root=model.body('shoulder_link').id
mass=model.body_subtreemass[root]
def sample(q,v,a):
 d.qpos[:]=q;d.qvel[:]=v;d.qacc[:]=a
 mj.mj_inverse(model,d)
 mj.mj_rnePostConstraint(model,d)
 t=d.qfrc_inverse.copy()
 f=d.cfrc_int[root].copy()
 origin=d.body("base_link").xpos.copy()
 f[:3]+=np.cross(d.subtree_com[model.body_rootid[root]]-origin,f[3:])
 jac=np.zeros((3,6));mj.mj_jacSubtreeCom(model,d,jac,root)
 return np.r_[t,f,prod(a)[1],.5*v@prod(v),d.qfrc_bias[1],jac.ravel(),d.subtree_com[root]-origin]
Z=np.zeros(6)
t0=sample(Q,Z,Z)
r=np.load('ur07/4/series.npy')
w=np.zeros(6);w[3]=speed/J[2,3]
e=np.zeros(6);e[3]=-.32;e[2]=(speed-e[3]*J[2,3])/J[2,2]
print('base',t0[:12],'mass',mass,'check',t0[8]-t0[0],model.body_rootid[root])
print('wrist',w,'elbow',e,'ceiling',sum(abs(J[2,3:]))*3*HALF/2)
def counter(x):
 return Q+(r[:,4:5]-Q[3])*x/direction[3],r[:,10:11]*x/direction[3]
def run(name,q,v):
 a=np.diff(v,axis=0,prepend=v[:1])/.002
 analyse(name,q,v,a)
 y=np.array([sample(*row) for row in zip(q,v,a)])
 ref=sample(q[0],Z,Z)
 jac=y[:,15:33].reshape(-1,3,6)
 force=mass*(np.einsum('tij,tj->ti',jac,a)+np.einsum('tij,tj->ti',np.gradient(jac,.002,axis=0),v))
 print('checks Fxyz/Mz',np.max(abs(force-(y[:,9:12]-ref[9:12]))),max(abs(y[:,8]-y[:,0])))
 series=y[:,:12]-ref[:12]
 print('peak Δtau,F,ΔM,components',np.max(abs(series[:,:6]),axis=0),np.max(np.linalg.norm(series[:,9:12],axis=1)),np.max(np.linalg.norm(series[:,6:9],axis=1)),abs(series[:,6:]).max(0))
 print('com travel mm', np.ptp(y[:,-3:],axis=0)*1e3)
 sample(q[0],Z,Z)
 lever=(pt(q[0]+np.eye(6)[1]*1e-6)[0,2]-pt(q[0])[0,2])*1e6
 i22=prod(np.eye(6)[1])[1]
 resp={}
 for freq in [5,6.065,8,10,10.1,15,20,30,45]:
  om=2*np.pi*freq
  drive=np.r_[-series[:,1]*lever/i22,np.zeros(500)]
  _,disp,_=signal.lsim(([1],[1,.1*om,om**2]),drive,np.arange(len(drive))*.002)
  resp[freq]=round(float(max(abs(disp))*1000),4)
 print('illustrative J2 displacement mm',resp)
 return dict(force=float(np.max(np.linalg.norm(series[:,9:12],axis=1))),moment=float(np.max(np.linalg.norm(series[:,6:9],axis=1))),torque=float(np.max(abs(series[:,1]))),energy=float(max(y[:,13])),alt=float(max(abs(y[:,12]))),grav=float(max(abs(y[:,14]))),total=float(max(abs(y[:,1]))),sensitivity=resp)
if __name__=='__main__':
 results={}
 for k,x in [('original',r),('5a',np.load('ur09/108.npy')),('5b',np.load('ur09/120.npy'))]:
  results[k]=run(k,x[:,1:7],x[:,7:13])
 for k,x in [('wrist',w),('elbow',e)]:
  results[k]=run(k,*counter(x))
 Path('load_results.json').write_text(json.dumps(results,indent=2))
