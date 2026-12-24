from pathlib import Path
import numpy as np,json,hashlib
def read(n):return [json.loads(x) for x in Path(n).read_text().splitlines() if x.endswith('}')]
def effective(seq,old):
    r=0.
    for i,h in enumerate(seq):
        if old:
            u=max(0,min(h*4,1))
            s=u**6*(7-6*u)
            r+=3.85*s-.35+s*(2+1.25*prev if i else 1)
            prev=s
        else:
            r+=float(np.interp(h,[0,.1,.2,.25,.3,.35,.4,.5],[0,.5,2,5,6,6.5,6.8,7]))
            if i>0 and min(h,seq[i-1])>=.25:r+=2
            if i==9 and min(seq[:10])>=.25:r+=10
    return r
root=Path('../plate150-min25-6313042')
a=read('start.full944000.jsonl');b=read(root/'start.full944000.jsonl');c=read('early.full944000.jsonl')
assert len(a)==len(b)==len(c)==100
err=[]
for x,y,z in zip(a,b,c):
    assert x['seed']==y['seed']==z['seed'] and x['mount']==y['mount']==z['mount']
    assert x['heights']==y['heights']
    err.append(abs(x['ret']-y['ret']-effective(x['heights'],False)+effective(x['heights'],True)))
print('max error in expected reward change',max(err))
assert max(err)<1.e-7
assert Path('initial.npz').read_bytes()==Path('start.npz').read_bytes()==(root/'start.npz').read_bytes()
logs=read('history.jsonl');assert logs[0]['gamma']==1. and logs[0]['n']==16384
for name,rows in [('start',a),('early',c)]:
    result=[x['heights'] for x in rows]
    print(name,'ten, ten >= 25 cm, first >=25 cm, mean h, median h, median RMS base Nm',sum(len(q)==10 for q in result),sum(len(q)==10 and min(q)>=.25 for q in result),sum(bool(q) and q[0]>=.25 for q in result),np.mean([z for q in result for z in q])*100,np.median([z for q in result for z in q])*100,np.median([r['load_rms'][0] for r in rows]))
print('early checkpoint step, sample count:',Path('early.log').read_text().strip())
