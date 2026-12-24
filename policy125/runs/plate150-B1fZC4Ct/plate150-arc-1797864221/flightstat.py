import numpy as np,json,sys
from pathlib import Path
for d in sys.argv[1:]:
 root=Path(d)
 rows=[json.loads(line) for line in (root/'runs.jsonl').read_text().splitlines() if line.endswith('}')]
 print(d,len(rows))
 for key in dict.fromkeys(r['mode'] for r in rows):
    a=[r for r in rows if r['mode']==key]
    angle=[];swing=[];v=[];hit=[];loads=[];jerk=[];wrist=[];velocity=[];mom=[];force=[]
    for r in a:
        t=np.load(root/(str(r['seed'])+'-'+key+'.npz'))['trace']
        if not len(t):continue
        tilt=np.rad2deg(np.arcsin(np.linalg.norm(t[:,50:52],axis=1).clip(0,1)))
        swing.append(tilt.max())
        loads.append(np.linalg.norm(t[:,8:11],axis=1).max())
        jerk.append(np.linalg.norm(t[:,41:44],axis=1).max())
        wrist.append(np.linalg.norm(t[:,11:14],axis=1).max())
        velocity.append(np.abs(t[:,23:26]).max())
        mom.append(np.linalg.norm(t[:,2:5],axis=1).max())
        force.append(np.linalg.norm(t[:,5:8],axis=1).max())
        if len(r['details']):
            j=np.argmin(abs(t[:,0]-r['details'][0][5]))
            angle.append(tilt[j]);hit.append(t[j,51]*57.3);v.append(r['details'][0][0])
    h=[r['heights'] for r in a]
    hz=[[round(np.median(u)*100,1).item(),len(u)] if u else [] for j in range(4) for u in [[z[j] for z in h if len(z)>j]]]
    band=sum(.25<=z<=.35 for hh in h for z in hh)
    triple=sum(len(hh)>=3 and all(.25<=z<=.35 for z in hh[:3]) for hh in h)
    print(key,'n',len(h),'band',band,'3x',triple,'hs',hz,'v,tilt,ny,sw,tau123,tau456,F,M',np.round([np.median(w) for w in [v,angle,hit,swing,loads,wrist,force,mom]],3),'blocks',sum(r['blocked']>0 for r in a))

