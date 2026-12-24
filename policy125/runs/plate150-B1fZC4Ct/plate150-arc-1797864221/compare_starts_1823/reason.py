from pathlib import Path
import numpy as np,json,sys
d=Path(sys.argv[1])
rows=list(map(json.loads,open(d/'traces.jsonl')))
for a,mode in [('post','wrist'),('later','wrist')]:
 group=[r for r in rows if r['tag']==a and r['mode']==mode]
 dest=d/(a+'-'+mode)
 miss={r['seed']:r for r in json.load(open(dest/'misses.json'))}
 outputs=[]
 for r in group:
  m=miss.get(r['seed'])
  if m is None or m['axis']!=1 or not m['postflight'] or m['postflight']<=.24:continue
  dat=np.load(dest/(str(r['seed'])+'.npz'))
  t=dat['series'];c=dat['cmd']
  k,time=next((k,u) for k,u in r['hits_at'] if abs(t[k,0]-(m['time']-m['postflight']))<.002)
  if t[k+1,6]<.8:continue
  cmd=c[c[:,0]<time-.10][-1]
  if abs(cmd[0]+cmd[5]-time)>.08:continue
  dir=np.sign(m['rel'][1])
  n=np.interp(time,t[:,0],t[:,11])
  outputs.append(dict(seed=r['seed'],stroke=next(i+1 for i,(j,u) in enumerate(r['hits_at']) if j==k),axisSign=dir,
    correction_deg=57.296*cmd[17],inclination_deg=float(np.degrees(np.arcsin(n))),
    vy_in=t[k-1,5],vy_out=t[k+1,5],y_miss_mm=m['rel'][1]*1e3,forecastY_mm=cmd[2]*1e3,impactY_mm=t[k,2]*1e3,offsetY_mm=t[k,14]*1e3))
 (dest/'before_miss.json').write_text(json.dumps(outputs,indent=2,default=float))
 print(a,'number',len(outputs),'angle out',sum(r['inclination_deg']*r['axisSign']>0 for r in outputs),'correction in',sum(r['correction_deg']*r['axisSign']<0 for r in outputs))
 print('vyin vyout tilt correction medians signed toward miss',np.median([[r[k]*r['axisSign'] for k in ('vy_in','vy_out','inclination_deg','correction_deg')] for r in outputs],axis=0))
 if a=='post':print(next(r for r in outputs if r['seed']==91326))
for src in ('runs','margins','interventions','winport'):
 data=list(map(json.loads,open(d/(src+'.jsonl'))))
 for key in dict.fromkeys((r["kind"],r["tag"],r["mode"]) for r in data):
  if key[0] not in ('full','m1','m3','m8','rollmargin','resetXY'):continue
  sub=[r for r in data if (r['kind'],r['tag'],r['mode'])==key]
  assert len(sub)==60 and len(set(r['seed'] for r in sub))==60
  print(key,sum(len(r['heights'])==10 for r in sub),sum(len(r['heights'])==10 and all(.25<=z<=.35 for z in r['heights']) for r in sub),sum(r['blocked']>0 for r in sub),sum(not r['held'] for r in sub),np.round(np.median([r['load_rms'] for r in sub],axis=0),2))

