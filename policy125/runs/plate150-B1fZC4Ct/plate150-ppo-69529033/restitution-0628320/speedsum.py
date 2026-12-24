from pathlib import Path
import numpy as np,json
root=Path(__file__).parent
rows=[json.loads(l) for l in open(root/'limits.jsonl') if l.endswith('}\n')]
base=list(map(json.loads,open(root/'tiny-floor85-40.jsonl')))
print('n, identical',len(rows),sum(x['standard']['heights']==y['heights'] for x,y in zip(rows,base)))
for name in ['standard','wrist','curve9','direct']:
    a=[x[name] for x in rows if 'v' in x[name]]
    print(name,len(a),'median speed, vz, center peak and tilt',*[round(float(np.median([x[k] for x in a])),4) for k in ('v','vz','center_peak','tilt')])
    print('speed>0.2',sum(x['v']>.20 for x in a),'first apex cm',round(float(np.mean([x['heights'][0]*100 for x in a if x['heights']])),2),'blocked',sum(x['blocked']>0 for x in a),'sat',sum(x['caps']>0 for x in a))
    for k in ('maxgoal','maxerr','maxrequest','maxref','maxjoint'):
        y=np.median([x[k] for x in a],axis=0)
        if k in ('maxgoal','maxerr'):y=np.degrees(y)
        print(k,np.round(y,3).tolist())
    print('accel, speed bound counts and n',*[sum(x[k] for x in a) for k in ['sat','bound','n']])

