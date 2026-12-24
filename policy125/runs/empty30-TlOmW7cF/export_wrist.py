from wrist_load import *
import base64,zlib
res=json.loads(Path('load_results.json').read_text())
raw=bytearray()
extra=dict(takes=[],winter=[],specs=[],loads=[None])
ref=json.loads(Path('ur09/checked.json').read_text())
for name,q,v in [('original',r[:,1:7],r[:,7:13])]+[(name,a[:,1:7],a[:,7:13]) for name,a in [('5a',np.load('ur09/108.npy')),('5b',np.load('ur09/120.npy'))]]+[(name,*counter(joints)) for name,joints in [('wrist',w),('elbow',e)]]+[(str(ms),rows[:,1:7],rows[:,7:13]) for ms,rows in [(120,np.load('ur10/120.npy')),(108,np.load('ur10/108.npy'))]]:
 a=np.diff(v,axis=0,prepend=v[:1])/.002
 stat=res[name]
 xyz=pt(q)
 z=xyz[:,2]-pt(Q)[0,2]
 vel=(pt(q+v*.00001)-pt(q-v*.00001))/.00002
 tcp=np.linalg.norm(pt(q+v*.00001,TCP)-pt(q-v*.00001,TCP),axis=1)/.00002
 hi=np.where((z[:-1]<0)&(z[1:]>=0)&(vel[:-1,2]>.17))[0]
 hits=[float(i-z[i]/(z[i+1]-z[i])) for i in hi]
 impact=np.array([[np.interp(i,np.arange(len(q)),col) for col in vel.T] for i in hits])
 info=dict(force=stat['force'],moment=stat['moment'],torque=stat['torque'],xy=np.max(np.linalg.norm(impact[:,:2],axis=1))*1000)
 print(name,info,impact[0])
 extra['loads'].append(info)
 if name in ('original','5a','5b'):continue
 if name.isnumeric():tcp=np.load('ur10/'+name+'.npy')[:,13]
 x=np.c_[q-Q,z,vel[:,2],tcp,a[:,1],a[:,3]]
 X=np.rint(x*([1.e6]*6+[1.e6,1.e5,1.e5,1.e3,1.e3])).astype('<i4')
 raw.extend(np.diff(X,axis=0,prepend=np.zeros_like(X[:1])).T.copy().tobytes())
 extra['takes'].append(dict(n=len(q),dt=2,hits=hits))
 pk=[stat[k] for k in ['alt','grav','total','energy']]
 extra['specs'].append(dict(pk=pk,span=float(np.ptp(z)*1000),sweep=np.ptp(q,axis=0).tolist()))
 bad=(q<ref['min'])|(q>ref['max'])
 extra['winter'].append(dict(n=len(q),nBad=int(np.any(bad,axis=1).sum()),bad=bad.sum(0).tolist(),peak=abs(a).max(0).tolist(),accBad=(abs(a)>2.00001).sum(0).tolist(),v=float(abs(v).max()),tcp=float(max(tcp)),min=np.rad2deg(q.min(0)).tolist(),max=np.rad2deg(q.max(0)).tolist()))
extra['bin']=base64.b64encode(zlib.compress(raw,9)).decode()
Path('wrist_extra.json').write_text(json.dumps(extra,separators=(',',':'),allow_nan=False))
