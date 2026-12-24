from pathlib import Path
import numpy as np, json, statistics, collections
root=Path(__file__).resolve().parent
def read(n):
    return [json.loads(l) for l in n.read_text().splitlines()]
a={p.stem[:-3]:read(p) for p in root.glob('*-40.jsonl') if p.read_bytes().endswith(b'\n') and len(p.read_text().splitlines())==40}
def q(z):
    if not z:return []
    return np.round(np.percentile(z,[10,50,90]),4).tolist()
def avg(z):return round(float(np.mean(z)),4) if z else None
for name in sorted(a,reverse=True):
    rows=a[name]
    base=a['tiny-base']
    assert all(x['seed']==y['seed'] and x['mount']==y['mount'] for x,y in zip(rows,base,strict=True))
    delta=[x['hits']-y['hits'] for x,y in zip(rows,base)]
    h=[x['heights'] for x in rows]
    print(name,'hits',avg([x['hits'] for x in rows]),'hist',dict(collections.Counter(len(z) for z in h)),'paired',dict(collections.Counter(delta)))
    print('height n mean nband',[(len(z),avg(z),sum(25<=v<=35 for v in z)) for j in range(3) if (z:=[100*y[j] for y in h if len(y)>j])], 'apex3',sum(len(z)>=3 for z in h),'blocked',sum(x['blocked']>0 for x in rows))
    for j in [0,1,2]:
        contacts=[x['contacts'][j] for x in rows if len(x['contacts'])>j]
        if not contacts:continue
        if j==0:
            print('passive set vs e measured',q([c['e'] for c in contacts]),q([c['e_actual'] for c in contacts if c.get('e_actual')]))
        if j==1:
            print('first active',len(contacts),'e set, actual, in, out, speed of plate, needed',*[q([c[k] for c in contacts if c.get(k)!=None]) for k in ('e','e_actual','in_vz','vz_out','p_vn','need')])
            print('speed target met',sum(c['p_vn']>=c['need'] for c in contacts),'out >= in',sum(c['vz_out']>=-c['in_vz'] for c in contacts if c.get('vz_out')!=None))
    if name.startswith('tiny') and ('hold'+name[4:] in a):
        comp=a['hold'+name[4:]]
        print('vs hold n better same worse',*[sum(np.sign(i['hits']-j['hits'])==k for i,j in zip(rows,comp)) for k in [1,0,-1]])
    print('decreasing pairs',sum(z[1]<z[0] for z in h if len(z)>1),'all 2',sum(len(z)>1 for z in h))

