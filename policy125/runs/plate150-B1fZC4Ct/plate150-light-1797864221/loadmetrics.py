from pathlib import Path
import numpy as np,sys,json
folder=Path(sys.argv[1])
rows=[json.loads(r) for r in (folder/'runs.jsonl').read_text().splitlines() if r.endswith('}')]
def norm(t):return np.linalg.norm(t,axis=1)
def rms(t):return np.mean(norm(t)**2)**.5
def measures(t):
 out={}
 for name,z in [('M',t[:,2:5]),('F',t[:,5:8]),('T',t[:,8:11]),('W',t[:,11:14]),('A',t[:,26:29]),('E',t[:,38:41]),('J',t[:,41:44])]:
    out[name]=rms(z)
    out['p'+name]=max(norm(z))
 out['travel']=np.degrees(norm(t[:,20:23]).sum()*.008)
 out['cmd']=np.degrees(norm(np.diff(t[:,32:35],axis=0)).sum())
 out['baseV']=rms(t[:,20:23])
 out['q4v']=rms(t[:,23:24])
 return out
out={}
for name in dict.fromkeys(r['mode'] for r in rows):
 a=[r for r in rows if r['mode']==name]
 data=[]
 for r in a:
    tr=np.load(folder/(str(r['seed'])+'-'+name+'.npz'))['trace']
    if not len(tr):continue
    h=r['details']
    # identical first 300ms after command, plus full observed segment
    s=measures(tr[:38])
    s.update({'all_'+k:v for k,v in measures(tr).items()})
    if h:
        s['v']=h[0][0];s['time']=h[0][5]-tr[0,0]
        u=tr[np.argmin(abs(tr[:,0]-h[0][5]))]
        for j in range(6):s['j'+str(j+1)]=u[44+j]
    data.append(s)
 def q(k):return np.round(np.percentile([d[k] for d in data if k in d],[50,90]),5).tolist()
 metrics={k:q(k) for k in set().union(*(set(d) for d in data))}
 heights=[r['heights'] for r in a]
 print(name,len(a),'block',sum(r['blocked']>0 for r in a),'held',sum(r['held'] for r in a),'sat',sum(r['sat'] for r in a))
 print(' '.join(f'{k}={metrics[k][0]:.4g}' for k in ('v','M','F','T','W','A','E','J','travel','cmd','pM','pF','pT','pW','j2','j3','j4')))
 print('all',' '.join(f'{k}={metrics["all_"+k][0]:.4g}' for k in ('M','F','T','W','A','E','J','travel','cmd','pM','pF','pT','pW')))
 z=[]
 for i in range(3):
    vals=[r[i] for r in heights if len(r)>i]
    z.append([len(vals),round(float(np.median(vals))*100,2) if vals else None,sum(.25<=v<=.35 for v in vals)])
 print('height',z,'band',sum(.25<=v<=.35 for r in heights for v in r))
 out[name]=dict(metrics=metrics,heights=z,n=len(a),observations=data)
(folder/'summary.json').write_text(json.dumps(out,indent=2,default=float))

