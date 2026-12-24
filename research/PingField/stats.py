import numpy as np, json
from pathlib import Path
data=json.loads(Path('paired.json').read_text())
def paired(before,after):
    a,b=map(np.array,[before,after])
    d=b-a
    return [float(np.mean(a)),float(np.mean(b)),float(np.mean(d)),np.percentile(np.random.default_rng(11).choice(d,(10000,len(d))).mean(1),[2.5,97.5]).tolist(),int(sum(d>0)),int(sum(d<0))]
def run(r):
    h=r['hits']
    tall=[a['apex'] for a in h[1:]]
    nf=0
    for a,b in zip(h,h[1:]):
        if b['t']-a['t']<.2:break
        nf+=1
    return dict(full=nf,all_full=r['nfull'],flights=r['flights'],flight_time=h[-1]['t']-h[0]['t'],long=int(nf>=10),bound=int('boundary' in r['reason']),**{'height'+str(i):100*(tall[i-1] if i<=len(tall) else 0.) for i in [1,2,3,4,5,6]})
stats={}
for k,arr in data.items():
    a,b=[list(map(run,c)) for c in zip(*arr)]
    stats[k]={key:paired([r[key] for r in a],[r[key] for r in b]) for key in a[0]}
    print(k,len(a))
    for key,z in stats[k].items():
        print(key,np.round(z[:3],3),np.round(z[3],3),z[4:])
Path('summary.json').write_text(json.dumps(stats,indent=2))
