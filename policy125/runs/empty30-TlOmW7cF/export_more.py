from compare_inertia import *
from pathlib import Path
import zlib,base64,json
w=json.loads(Path('ur09/checked.json').read_text())
raw=bytearray()
extra=dict(takes=[],winter=w,specs=[])
for no,name in enumerate(['ur07/4/approach','ur07/4/series','ur09/108','ur09/120']):
 a=np.load(name+'.npy')
 t=a[:,0]-a[0,0];q=a[:,1:7];v=a[:,7:13]
 assert np.allclose(np.diff(t),.002,rtol=0.,atol=1.e-10)
 acc=np.diff(v,axis=0,prepend=v[:1])/.002
 z=pt(q)[:,2]-pt(Q)[0,2]
 vz=(pt(q+v*.00001)[:,2]-pt(q-v*.00001)[:,2])/.00002
 hit=np.where((z[:-1]<0)&(z[1:]>=0)&(vz[:-1]>.17))[0]
 hits=[float(i-z[i]/(z[i+1]-z[i])) for i in hit]
 x=np.c_[q-Q,z,vz,a[:,13],acc[:,1],acc[:,3]]
 if no>=2:
  X=np.rint(x*([1.e6]*6+[1.e6,1.e5,1.e5,1.e3,1.e3])).astype('<i4')
  raw.extend(np.diff(X,axis=0,prepend=np.zeros_like(X[:1])).T.copy().tobytes())
  extra['takes'].append(dict(n=len(q),dt=2,hits=hits))
 dyn=[]
 for qi,vi,ai in zip(q,v,acc):
  d.qpos[:]=qi;d.qvel[:]=vi;d.qacc[:]=ai;mj.mj_inverse(model,d)
  ma=prod(ai)[1];t2=d.qfrc_inverse[1];ek=.5*vi@prod(vi)
  d.qvel[:]=0;mj.mj_forward(model,d);dyn.append([ma,d.qfrc_bias[1],t2,ek])
 pk=np.max(np.abs(dyn),axis=0)
 spec=dict(pk=pk.tolist(),span=float(np.ptp(z)*1000),sweep=np.ptp(q,axis=0).tolist())
 extra['specs'].append(spec)
 print(name,pk,spec['sweep'],len(a))
extra['bin']=base64.b64encode(zlib.compress(raw,9)).decode()
Path('ur09/extra.json').write_text(json.dumps(extra,separators=(',',':'),allow_nan=False))
