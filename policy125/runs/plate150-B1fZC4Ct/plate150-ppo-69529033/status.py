"""Read-only checks on completed PPO updates and the direct-action interface."""
from pathlib import Path
import numpy as np, json
from player150 import Player,forward
from profile150 import ctrl
def read(name):
    with open(name+'.jsonl') as f:
        return [json.loads(r) for r in f if r.endswith('}\n')]
m=read('metrics')
tr=[v for v in m if v['phase']=='train']
print('latest',m[-1]['phase'],m[-1]['update'],m[-1]['steps'])
if tr:
    print('last 10 mean KL, clip, ret, raw hits',np.mean([[v[k] for k in ('kl','clip','ret','raw_hits')] for v in tr[-10:]],0).round(5))
    print('exploration std, rad',np.round(tr[-1]['std_rad'],7))
for v in [r for r in m if r['phase']=='eval'][-4:]:
    print('eval', {k:round(v[k],3) for k in ('update','ten_reached','ten_in_band','three_in_band','first_apex_cm','raw_hits','in_band_per_start','activated','held','arm_blocked','ret') if v[k] is not None})
    print('load RMS',np.round(v['load_rms'],3),'velocity deg/s',np.round(np.degrees(v['qd_rms']),3))
assert not any(Path(n).exists() for n in ('post.npz','arc150.py','original150.py'))
assert np.array_equal(ctrl.ACC[:6],[6,6,6,9,9,6])
a=read('mounts150')
assert len(a)==288
with np.load('initial.npz') as b,np.load('last.npz') as f,np.load('j9u64.npz') as p:
    keys=[k for k in p.files if not k.startswith('5.')]
    assert all(np.array_equal(p[k],b[k]) for k in keys)
    W=b['5.actor.weight']
    np.testing.assert_allclose(W@W.T,np.eye(6)*1e-4,atol=1.e-9)
    assert np.all(b['5.actor.bias']==0) and np.ptp(b['5.log_std'])==0
    assert np.isfinite(np.concatenate([f[k].ravel() for k in f])).all()
    print('pretrained parameters',sum(p[k].size for k in keys),'initial actor row norms',np.linalg.norm(W,axis=1).round(6))
    changes=np.max(abs(f['5.actor.weight']-W),axis=1)
    print('max change in attention query and six actor rows',np.max(abs(f['0.q.weight']-b['0.q.weight'])),changes)
    assert np.all(changes>0) and np.any(f['0.q.weight']!=b['0.q.weight'])
    w=dict(f)
q=np.array(a[0]['goal'])
player=Player(q)
player.plan=(np.array([.02,.01,.13]),np.array([.02,.01,1.]),0.,.3,np.array([.022,.018]),1.9)
for i in range(60):
    state=player.update(dict(t=i/60,q=q,dq=np.zeros(6),ref=q,dref=np.zeros(6),updates=[]))
    assert np.array_equal(player.goal(np.zeros(6)),q)
    assert np.isfinite(forward(state,w)).all()
# Alternate both signs immediately and check the same command after different histories.
# Pure conversion test, no commands sent even to the simulated controller.
rng=np.random.default_rng(42)
for grip in a:
    base=np.array(grip['goal'])
    p=Player(base)
    probes=np.deg2rad(np.vstack([np.eye(6)*15,-np.eye(6)*15,rng.uniform(-25,25,(10,6)),np.zeros(6)]))
    actual=np.stack([p.goal(v) for v in probes])
    np.testing.assert_allclose(actual,base+probes,rtol=0,atol=1.e-12)
print('direct mapping, all six axes, both signs, immediate reversal and reset OK,',len(a)*len(probes),'commands')

