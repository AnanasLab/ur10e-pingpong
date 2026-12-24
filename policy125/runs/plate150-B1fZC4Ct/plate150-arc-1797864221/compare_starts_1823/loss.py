from pathlib import Path
import numpy as np,json,sys
d=Path(sys.argv[1])
rows=list(map(json.loads,open(d/'traces.jsonl')))
for a,mode in dict.fromkeys((r["tag"],r["mode"]) for r in rows):
 group=[r for r in rows if r['tag']==a and r['mode']==mode]
 dest=d/(a+'-'+mode)
 out=[];radii=[];clippings=[];rough=[];tilts=[]
 for r in group:
  dat=np.load(dest/(str(r['seed'])+'.npz'))
  t=dat['series'];c=dat['cmd']
  if not len(t):continue
  # cmd = t, destXY, vxy, eta, incoming, relative goal 6, margin, slow4, mid
  clippings.append(np.mean(c[:,13]<1e-8))
  for j,(k,time) in enumerate(r['hits_at']):
   if j>=10:break
   radii.append([j+1,np.linalg.norm(t[k,13:15])*1000,float(t[k,18]),t[k,12],t[k,9],t[k,11]])
  if len(r['heights'])==10:continue
  if r['end']!='drop':
   rough.append((r['seed'],r['end'],len(r['hits_at']),len(r['heights'])));continue
  # last downward crossing of the tangent plane by the sphere bottom
  idx=np.where((t[:-1,15]>=.020)&(t[1:,15]<.020))[0]
  if not len(idx):
   rough.append((r['seed'],'nocross',float(t[0,15]),float(t[-1,15])));continue
  i=int(idx[-1]+1)
  left=t[i-1];right=t[i];x=left+(right-left)*((left[15]-.020)/(left[15]-right[15]))
  # Was the previous hit on the rim? Include any abrupt deflection.
  last=[k for k,u in r['hits_at'] if t[k,0]<x[0]-.05]
  prev=t[last[-1]] if last else None
  axis=int(np.argmax(np.abs(x[13:15])))
  info=dict(seed=r['seed'],time=x[0],margin=np.max(np.abs(x[13:15]))-.075,ball=x[1:3],center=x[7:9],rel=x[13:15],axis=axis,
      prev_z=r['heights'][-1] if r['heights'] else 0.,postflight=x[0]-prev[0] if last else None,
      prev=prev[13:15] if last else None,prev_normal=prev[10:12] if last else None,
      v=x[4:6],surface=x[9])
  for ms in (150,100,50):
   choices=c[c[:,0]<=x[0]-.001*ms]
   if not len(choices):continue
   cmd=choices[-1];look=cmd[5]+cmd[0]-x[0]
   info[str(ms)]=dict(pred=cmd[1:3],eta_error=look,neutral=cmd[13],rawY=cmd[15],goalY=cmd[18]*.30 if mode=='wrist' else cmd[18],vy=cmd[4])
  out.append(info)
 def stat(v):
  return np.round(np.percentile(v,[10,50,90]),2).tolist() if len(v) else '-'
 print(a,mode,len(group),'drop',len(out),'other',rough[:4],'clamp6',stat(clippings))
 print('controlled radial median by index',[(j,round(np.median([x[1] for x in radii if x[0]==j]),1)) for j in range(1,7) if any(x[0]==j for x in radii)])
 print('prev_z<10',sum(0<r['prev_z']<.10 for r in out),'prev near edge',sum(r['prev'] is not None and np.max(np.abs(r['prev']))>.07 for r in out),'first miss',sum(r['prev'] is None for r in out),'edge exceeded',sum(r['margin']>0 for r in out))
 for axis in (0,1):
  b=[r for r in out if r['axis']==axis]
  print('axis',axis,len(b),'pos',sum(r['rel'][axis]>0 for r in b),'margin',stat([r['margin']*1000 for r in b]),'velocity',stat([abs(r['v'][axis]) for r in b]))
  for ms in ['150','100']:
   good=[r for r in b if ms in r and abs(r[ms]['eta_error'])<.08]
   print(ms,len(good),'pred error mm',stat([abs(r[ms]['pred'][axis]-r['ball'][axis])*1000 for r in good]),'ball mm',stat([abs(r['ball'][axis])*1000 for r in good]),'center toward mm',stat([r['center'][axis]*np.sign(r['ball'][axis])*1000 for r in good]),'J6 clamp',sum(r[ms]['neutral']<1e-8 for r in good))
 (dest/'misses.json').write_text(json.dumps(out,default=lambda v:np.asarray(v).tolist(),indent=1))
p=np.load('../../ping-j45-2JTfy1e9/b1.0-wrist-trial-j9u64-571194-100.npz')
print('J9 archived radial mm',np.round(np.median(p['radius'][3,:,1:9],axis=0)*1e3,1))

