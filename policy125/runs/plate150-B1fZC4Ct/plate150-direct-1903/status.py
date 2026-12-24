"""Check a live or finished run, including the zero-output and axis-independence tests."""
from pathlib import Path
import numpy as np, json
from player150 import Player,forward
from profile150 import ctrl
def read(name):
    with open(name+'.jsonl') as f:
        return [json.loads(r) for r in f if r.endswith('}\n')]
m=read('metrics')
print('latest',m[-1]['phase'],m[-1]['update'],m[-1]['steps'])
for v in [r for r in m if r['phase']=='eval'][-6:]:
    print('eval', {k:round(v[k],3) for k in ('update','ten_reached','ten_in_band','three_in_band','first_apex_cm','raw_hits','in_band_per_start','activated','held','arm_blocked','ret') if v[k] is not None})
    print('load RMS',np.round(v['load_rms'],3),'velocity deg/s',np.round(np.degrees(v['qd_rms']),3))
assert not any(Path(n).exists() for n in ('post.npz','arc150.py','original150.py'))
assert np.array_equal(ctrl.ACC[:6],[6,6,6,9,9,6])
a=read('mounts150')
assert len(a)==288
with np.load('initial.npz') as b,np.load('last.npz') as f,np.load('j9u64.npz') as p:
    keys=[k for k in p.files if not k.startswith('5.')]
    assert all(np.array_equal(p[k],b[k]) for k in keys)
    print('pretrained parameters',sum(p[k].size for k in keys))
    print('max change in attention query and six actor rows',np.max(abs(f['0.q.weight']-b['0.q.weight'])),np.max(abs(f['5.weight'][:6]-b['5.weight'][:6]),axis=1))
    w=dict(f)
print('timing and tracking inputs',w['5.weight'][:6,146:].round(4))
q=np.array(a[0]['goal'])
player=Player(q)
player.plan=(np.array([.02,.01,.13]),np.array([.02,.01,1.]),0.,.3,np.array([.022,.018]),1.9)
for i in range(60):
    state=player.update(dict(t=i/60,q=q,dq=np.zeros(6),ref=q,dref=np.zeros(6),updates=[]))
    assert np.array_equal(player.goal(np.zeros(6)),q)
    assert np.isfinite(forward(state,w)).all()
for j in range(6):
    for sign in (-1,1):
        p=Player(q)
        delta=p.goal(sign*np.eye(6)[j])-q
        assert np.count_nonzero(delta)==1 and delta[j]*sign>0
print('zero-output test and six independent controls in both directions passed')
for phase in ('eval','train'):
    group=[r for r in m if r['phase']==phase]
    j=group[-1]['update']
    stream='validation' if phase=='eval' else 'training'
    if Path(stream+'.jsonl').stat().st_size>100_000_000:continue
    rows=[r for r in read(stream) if r['update']==j]
    seq=[r['heights'] for r in rows]
    print(phase,j,'count / mean height cm by apex',[(len(v),round(100*np.mean(v),1)) for n in range(10) if (v:=[z[n] for z in seq if len(z)>n])])
