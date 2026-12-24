"""Audit weights, trial pairing and progress without touching the ongoing training."""
import json, hashlib, numpy as np
from pathlib import Path
from player150 import Player
from holdout import describe
def read(n):
    return [json.loads(x) for x in open(n) if x.endswith('}\n')]
m=read('metrics.jsonl')
print('latest',m[-1]['phase'],m[-1]['update'],m[-1]['steps'])
for r in [x for x in m if x['phase']=='eval'][-5:]:
    print('eval',r['update'],'hits',r['raw_hits'],'reached',r['ten_reached'],'target',r['ten_in_band'],'moment',round(r['load_rms'][0],3))
with np.load('chosen44.npz') as z,np.load('initial.npz') as i,np.load('last.npz') as t:
    assert set(z.files)==set(i.files)==set(t.files)
    assert all(np.array_equal(z[k],i[k]) for k in z.files)
    assert all(np.all(np.isfinite(t[k])) for k in z.files)
    print('attention, phase x speed, actor changes',*[np.max(abs(t[k]-z[k])) for k in ('0.q.weight','cross','5.actor.weight')])
    assert not Path('post.npz').exists()
    assert not Path('arc150.py').exists()
# Probe angle conversion only, off the trajectory.
rng=np.random.default_rng(5914)
for grip in read('mounts150.jsonl'):
    q=np.array(grip['goal']);p=Player(q)
    x=np.deg2rad(np.vstack([np.eye(6)*15,-np.eye(6)*15,rng.uniform(-25,25,(10,6)),np.zeros(6)]))
    np.testing.assert_allclose(np.stack([p.goal(a) for a in x]),q+x,atol=1.e-12,rtol=0.)
print('mapping passed')
files=['before','selected','paired','before_83','selected_83','paired_83','before_85','selected_85','paired_85','still']
data={k:read(k+'-944000.jsonl') for k in files if Path(k+'-944000.summary').exists()}
if data:
    base=data['paired']
    for k,rows in data.items():
        assert len(rows)==len(base)==100
        assert all((u['seed'],u['mount'])==(v['seed'],v['mount']) for u,v in zip(rows,base))
        stats=describe(rows)
        print(k,'mean/median 10 10inband first v rms held blocked',*[round(float(stats[n]),4) for n in ('apex_mean','median','ten','band','first','v','load','hold','blocked')])
        print('better equal worse than paired',*[sum(np.sign(len(r['heights'])-len(old['heights']))==n for r,old in zip(rows,base)) for n in (1,0,-1)])
    print('10 in band',[(x['seed'],[round(100*y,1) for y in x['heights']]) for x in base if len(x['heights'])==10 and all(.25<=y<=.35 for y in x['heights'])][:2])
if Path('cross_checked.jsonl').exists():
    names={hashlib.sha256(Path(k+'.npz').read_bytes()).hexdigest()[:16]:k for k in ('paired','chosen44')}
    for r in read('cross_checked.jsonl'):
        assert r['weights'] in names
        print('vision',names[r['weights']],r['seed'],r['arm'],r['heights_cm'],r['held'],r['blocked'])

    for name in ['chosen44','paired']:
        for seed in [5,2,4]:
            arms={r['arm']:r for r in read('cross_checked.jsonl') if names[r['weights']]==name and r['seed']==seed}
            assert len(arms)==2 and arms['sensor']['neutral']==arms['rgb']['neutral']
            assert arms['rgb']['images']>0
with np.load('paired.npz') as z:
    assert all(np.isfinite(z[k]).all() for k in z)
for suffix in ['','_83','_85']:
    first=data['before'+suffix];second=data['paired'+suffix]
    diff=np.array([len(y['heights'])-len(x['heights']) for x,y in zip(first,second)])
    print('paired gain',suffix,(diff>0).sum(),(diff==0).sum(),(diff<0).sum())
print(Path('j4_first.log').read_text())

