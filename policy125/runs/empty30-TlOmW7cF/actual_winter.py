exec(open('winter_check.py').read().split("for name in ['approach'")[0])
ctl=c.Controller(guard=guard)
for f in sorted(Path(sys.argv[1]).glob('1*.npy')):
 d=np.load(f)
 q=d[:,1:7];v=d[:,7:13]
 a=np.diff(v,axis=0)/np.diff(d[:,0])[:,None]
 print(f,len(q),np.max(abs(a),axis=0))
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
 print('gap',gap,'min',np.degrees(q.min(0)).round(2),'bad',fault,stop,ref)
 bad=(q<c.MIN[:6])|(q>c.MAX[:6])
 result[f.stem]=dict(n=len(q),min=np.rad2deg(q.min(0)).round(4).tolist(),max=np.rad2deg(q.max(0)).round(4).tolist(),bad=bad.sum(0).tolist(),nBad=int(np.any(bad,axis=1).sum()),peak=np.abs(a).max(0).round(5).tolist(),accBad=(abs(a)>c.ACC[:6]+1e-8).sum(0).tolist(),v=np.abs(v).max(),tcp=d[:,13].max(),guard=[fault,stop,ref])
(Path(sys.argv[1])/'checked.json').write_text(json.dumps(result,indent=2))
