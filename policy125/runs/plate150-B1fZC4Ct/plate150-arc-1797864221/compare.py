"""Paired serving conditions, consecutive controlled returns and comparable load intervals."""
from pathlib import Path
import numpy as np,json
out={}
for path,step in [('../plate150-light-1797864221/matched','231'),('tuned271','271'),('tuned_post',str(json.load(open('post.json'))['update']))]:
    root=Path(path)
    rows=list(map(json.loads,(root/'runs.jsonl').read_text().splitlines()))
    data=json.load(open(root/'summary.json'))
    for mode in data:
        a=[r for r in rows if r['mode']==mode]
        assert [x['seed'] for x in a]==list(range(91320,91380))
        assert not any(r['early'] or not r['held'] or r['blocked'] or r['sat'] for r in a)
        m=data[mode]['metrics']
        valid=lambda r,n:len(r['heights'])>=n and all(.25<=z<=.35 for z in r['heights'][:n])
        d=dict(n=len(a),height_ok=[sum(valid(r,n) for r in a) for n in (1,3,5,10)],reached=[sum(len(r['heights'])>=n for r in a) for n in (1,3,5,10)],metrics={k:m[k][0] for k in ['v','travel','T','W','M','F','E','J','pW','all_pW','all_pM','j2','j3','j4']})
        swing=[];angle=[];qdelta=[];count=0
        for r in a:
            tr=np.load(root/(str(r['seed'])+'-'+mode+'.npz'))['trace']
            assert len(tr)>=38
            tilt=np.degrees(np.arcsin(np.linalg.norm(tr[:,50:52],axis=1).clip(0,1)))
            swing.append(tilt.max());qdelta.append(np.rad2deg(np.ptp(tr[:,14:20],axis=0)))
            if r['details']:angle.append(tilt[np.argmin(abs(tr[:,0]-r['details'][0][5]))])
        d.update(swing_tilt=float(np.median(swing)),first_tilt=float(np.median(angle)),median_ranges_deg=np.median(qdelta,axis=0).tolist())
        out[mode+'_'+step]=d
        print(mode,step,d['height_ok'],d['reached'],np.round(d['median_ranges_deg'],3))
if Path('cross_checked.jsonl').exists():
    a=list(map(json.loads,open('cross_checked.jsonl')))
    for w in set(r['weights'] for r in a):
        for seed in [5,2,1,4]:
            b=[r for r in a if r['seed']==seed and r['weights']==w]
            if len(b)==2:
                assert np.allclose(b[0]['neutral'],b[1]['neutral'],atol=1e-8,rtol=0.)
                assert b[0]['impacts'][0]==b[1]['impacts'][0]
                print('same neutral and passive impact',seed,b[0]['heights_cm'],b[1]['heights_cm'])
Path('comparison.json').write_text(json.dumps(out,indent=2))

