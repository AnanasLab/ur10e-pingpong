"""Finite differences of the Lab controller setpoint and energy transfer at contact."""
from pathlib import Path
import numpy as np,csv,json
rows=[]
for tag in ['hfirm32','ctrl120','both120']:
 for b in [1.,.9,.8]:
    p=f'b{b}-wrist-trial-{tag}-642100-20'
    support=np.load(p+'-support.npz')
    meta=json.loads(Path(p+'-lab.json').read_text())
    with np.load(p+'.npz') as data:
        for i,k in enumerate(sorted(support.files,key=int)):
            s=support[k]
            contacts=np.flatnonzero(s[:,21]>0)
            if len(contacts)<11 or data['hits'][3,i,0]<10:continue
            chunk=s[contacts[5]+1:contacts[10]+1]
            a=np.abs(np.diff(chunk[:,22:28],n=2,axis=0))/.008**2
            vz=chunk[:,8]
            pre=s[contacts[5:10]-1,8]
            rows.append(dict(model=tag,wn=b,trial=i,amax=float(a.max()),at_99pct=float(np.mean(a.max(1)>=5.94)),
                       vzmax=float(vz.max()),vz_pre=float(pre.mean()),h10_cm=float(100*data['heights'][3,i,10]),
                       blocked=int(meta[k]['blocked']),sat=int(data['loads'][3,i,6])))
    sub=[r for r in rows if r['model']==tag and r['wn']==b]
    print(tag,b,len(sub),{k:round(float(np.median([r[k] for r in sub])),4) for k in list(rows[0])[3:]})
with open('drive_diagnostic.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
