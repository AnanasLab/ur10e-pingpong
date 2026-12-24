from pathlib import Path
import numpy as np,json
root=Path(__file__).parent
ns=[]
for name,info in json.load(open(root.parent/'grip49/poses.json')).items():
 f=root/(name+'.npz')
 if not f.exists() or not (root/(name+'_actor.npz')).exists():continue
 a=np.load(f);b=np.load(root/(name+'_actor.npz'));m=json.load(open(root/(name+'.json')))
 assert np.allclose(a['incoming'],np.load(root.parent/'select_v8'/f.name)['incoming'])
 hits=a['hits'];n=max(0,len(hits)-1);ns.append(n)
 t=a['rec'][-1,0]; p=a['rec'][-1,13:16];h=a['h']
 print(name,n,'t',round(t,2),'end',np.round(p*1000),m['reason'] or 'fall','mm',np.round(hits[-1,1:3]*1000,1) if len(hits) else '-','cm',np.round(h[-3:]*100,1),'calls',m['calls'],'lead',m['lead'],'limits',m['limits'],'updates',m['updates'])
if ns:print(len(ns),sum(ns),np.median(ns),max(ns))
