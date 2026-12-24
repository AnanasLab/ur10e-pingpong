from pathlib import Path
import numpy as np,json
root=Path(__file__).parent
ns=[];allerr=[];allxy=[];tot=np.zeros(4)
for name,info in json.load(open(root.parent/'grip49/poses.json')).items():
 f=root/(name+'.npz')
 if not f.exists() or not (root/(name+'_actor.npz')).exists():continue
 a=np.load(f);b=np.load(root/(name+'_actor.npz'));m=json.load(open(root/(name+'.json')))
 assert np.allclose(a['incoming'],np.load(root.parent/'select_v8'/f.name)['incoming'])
 hits=a['hits'][1:];n=len(hits);ns.append(n);r=a['rec'];fc=b['forecasts'];errs=[]
 xy=hits[:,1:3]*1000 if n else np.empty((0,2));edge=np.abs(xy).max(axis=1)
 for h in hits:
  i=np.searchsorted(fc[:,0],h[0]-.15,'right')-1
  if i<0 or abs(fc[i,0]-h[0]+.15)>.04:continue
  true=np.array([np.interp(h[0],r[:,0],r[:,j]) for j in [13,14]])-[.1,-.98]
  errs.append(1000*(fc[i,4:6]-true))
 allerr.extend(errs);allxy.extend(xy);tot+=[m['lead'],m['limits'],m['speed'],len(b['steps'])]
 print(name,n,sum(edge<=75),sum(edge<=65),m['reason'] or 'fall','last',xy[-1:].round(1),'last e',np.round(errs[-1:],1),'height',round(np.median(a['h'])*100,1) if len(a['h']) else '-')
if ns:
 print('N,summed,median,mean,max',len(ns),sum(ns),np.median(ns),np.mean(ns),max(ns))
 e=np.array(allerr);z=np.abs(allxy).max(1)
 print('err',len(e),np.percentile(np.linalg.norm(e,axis=1),[50,95]),'xy median',np.median(e,axis=0),'inside',sum(z<=75),sum(z<=65),'interventions',tot,tot[:3]/tot[3])
