"""Paired differences for identical grasps, ball states and randomization seeds."""
import json, csv
from pathlib import Path
import numpy as np
from pose import errors,score
from metrics import estimate
folders=[Path('eval'),Path('sides/eval')]
def load(name):
    return [dict(np.load(f/name)) if name.endswith('.npz') else json.loads((f/name).read_text()) for f in folders]
poses=load('all.npz'); data=load('results.npz'); trials=load('control.json')
for v in data: v['dist']=estimate(v)[1]
def pick(ds,split):
    a,b=[{k:v[d['part']==split] for k,v in d.items() if k in ds[0].keys() and k in ds[1].keys()} for d in ds]
    for k in ('ids','frame','Y','ball','cams','exposure','at','empty'):
        if k in a:np.testing.assert_array_equal(a[k],b[k])
    assert (a['side']==1-b['side']).all()
    return [{k:np.where((a['side']==s).reshape((-1,)+(1,)*(v.ndim-1)),v,b[k]) for k,v in a.items()} for s in (0,1)]
rng=np.random.default_rng(6329127)
def bootstrap(a,b):
    ix=rng.integers(0,len(a),size=(8000,len(a)))
    return dict(red_minus_black=float(np.median(a)-np.median(b)),ci95=np.quantile(np.median(a[ix],axis=1)-np.median(b[ix],axis=1),[.025,.975]).tolist())
def matched(pair,side,ids,mode):
    assert np.array_equal(ids,pair[0]['ids']) and pair[0]['ids']==pair[1]['ids']
    c=[np.array(p[mode]['counts']) for p in pair]
    x,y=[np.where(side==i,c[0],c[1])>=10 for i in (0,1)]
    return dict(n=len(x),red=int(x.sum()),black=int(y.sum()),both=int((x&y).sum()),red_only=int((x&~y).sum()),black_only=int((y&~x).sum()))
out={}
with open('eval/pose_errors.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['split','id','side','angle_error_deg','center_error_mm','du_mm','dv_mm','dn_mm'])
    for split in ('test','stress'):
        d=out[split]={}; groups=[]; pp=pick(poses,split)
        for key,p,v in zip(('red','black'),pp,pick(data,split)):
            a,m=errors(p['Y'],p['selected']);groups.append((a,m))
            for i,err,mm,offset in zip(p['ids'],a,m,p['selected'][:,2:]-p['Y'][:,2:]):w.writerow([split,i,key,err,mm,*offset])
            z=d[key]=score(p['Y'],p['selected'])
            s=v['stats'];dist=v['dist'][~v['empty']]
            z.update(iou=float(s[:,:,10].mean()),tp=int(s[:,:,4].sum()),visible=int(s[:,:,0].sum()),within5=int((dist<=5).sum()),total=len(dist),ball_mm50=float(np.nanmedian(dist)))
        d['tilt']=bootstrap(groups[0][0],groups[1][0]);d['center']=bootstrap(groups[0][1],groups[1][1])
        ids=pp[0]['ids'];side=poses[0]['side'][poses[0]['part']==split]
        d['control']=matched([p[split] for p in trials],side,ids,'learned')
        if split=='test' and (folders[1]/'live.json').exists():
            live=load('live.json');n=len(live[0]['ids'])
            for mode in ['corrected','raw']:
                if mode in live[1]:d['RGB_'+mode]=matched(live,side[:n],ids[:n],mode)
Path('eval/paired.json').write_text(json.dumps(out,indent=2,allow_nan=False))
for k,g in out.items():
    for s in ('red','black'):
        print(k,s,[round(g[s][p],5) for p in ('p50','p90','le05','mm50','iou','tp','visible','within5','total','ball_mm50')])
    print({k:v for k,v in g.items() if k not in ('red','black')})
