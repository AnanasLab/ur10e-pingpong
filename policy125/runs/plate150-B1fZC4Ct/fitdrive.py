from identify import *
samples=list(datafiles())
def error(x,rec):
 q,u,v=read(rec);y,dy=sim(u,q[0],x)
 return np.c_[y-q,.033*(dy-v)]
p0=json.loads(Path('refit.json').read_text())
params=list(p0.values())
rows=[]
for g,f in samples:
 q,u,v=read(f)
 x=least_squares(lambda x:error(x,f).ravel()*1000,params,bounds=([8,.2,0],[100,2.,18])).x
 tail=np.flatnonzero(np.max(np.abs(np.diff(u,axis=0)),1)>1.e-6)[-1]+1
 a=error(params,f)
 rows.append(dict(group=g,file=str(f),joint_rmse_mrad=float(np.mean(a[:,:6]**2)**.5*1e3),tail_ms=int(8*(len(u)-tail)),tail_rms_rad_s=float(np.mean((a[tail:,6:]/.033)**2)**.5),params=x.tolist()))
print('per trace',np.percentile([r['params'] for r in rows],[10,50,90],axis=0))
Path('drives.json').write_text(json.dumps(rows,indent=2))
