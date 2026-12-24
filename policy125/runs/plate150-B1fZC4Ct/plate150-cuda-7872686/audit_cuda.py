"""Audit three fixed states on paired full and CUDA starts, independently from rolling checkpoints."""
import json, hashlib
import numpy as np
from pathlib import Path
def read(n):return [json.loads(i) for i in open(n) if i.endswith('}\n')]
m=np.load('mounts.npy');cases=np.load('test_cases.npy')
assert m.shape==(288,159) and cases.shape==(100,76)
assert np.allclose(m[:,75:111].reshape(-1,6,6),m[:,75:111].reshape(-1,6,6).transpose(0,2,1))
assert np.linalg.eigvalsh(m[:,75:111].reshape(-1,6,6)).min()>0
assert np.load('contact.npy')[:,0].min()>=40
assert np.array_equal(cases[:,0],np.arange(944000,944100)%40)
keys=('cpu_at_launch','checkA','checkB')
for k in keys:
    z=np.load(k+'.npz');orig=np.load('cpu_at_launch.npz')
    assert set(orig.files)==set(z.files)
    assert all(np.isfinite(z[x]).all() for x in z.files)
    if k!=keys[0]:
        assert all(np.max(abs(z[x]-orig[x]))>0 for x in ('cross','0.q.weight','5.actor.weight','5.log_std'))
    rows=read(k+'.full944000.jsonl')
    assert len(rows)==len(cases) and all(row['seed']==944000+i and row['mount']==1+(944000+i)%40 for i,row in enumerate(rows))
    gpu=np.load(k+'.validation.npz')
    h=gpu['heights'];stats=gpu['stats']
    assert np.all(stats[:,0]==1) and np.all(stats[:,15]==cases[:,0]) and np.allclose(cases[:,14],stats[:,24]) and np.allclose(cases[:,1],stats[:,25])
    assert np.isfinite(stats).all() and np.all(stats[:,16:24].mean(0)>0)
    full=np.array([len(r['heights']) for r in rows])
    goal=np.array([len(r['heights'])==10 and all(.25<=q<=.35 for q in r['heights']) for r in rows])
    if k==keys[0]:baseline=full;target=goal
    valid=(stats[:,1]>0)&(full>0)
    absolute=np.abs(stats[valid,4]-np.array([r['heights'][0] for r in rows if r['heights']])) if valid.sum()==(full>0).sum() else np.abs(stats[valid,4]-np.array([r['heights'][0] if r['heights'] else 0 for r in rows])[valid])
    output=dict(weights=k,sha256=hashlib.sha256(Path(k+'.npz').read_bytes()).hexdigest(),
      full_mean=full.mean(),full_ten=int((full==10).sum()),full_band=int(goal.sum()),gpu_ten=int((stats[:,1]==10).sum()),
      gpu_band=int(stats[:,3].sum()),paired_ten_disagreements=int(((stats[:,1]==10)!=(full==10)).sum()),
      paired_band_disagreements=int((stats[:,3]!=goal).sum()),paired_median_first_height_abs_cm=100*np.median(absolute),
      won_ten=int(((full==10)&(baseline<10)).sum()),lost_ten=int(((full<10)&(baseline==10)).sum()),
      won_band=int((goal&~target).sum()),lost_band=int((~goal&target).sum()),held=int(sum(x['held'] for x in rows)),blocked=int(sum(x['blocked']>0 for x in rows)),
      moment=np.median([r['load_rms'][0] for r in rows]),force=np.median([r['load_rms'][1] for r in rows]),
      rms_jerk=np.median([np.sqrt(r['motion'][4]) for r in rows]))
    print(json.dumps(output))

