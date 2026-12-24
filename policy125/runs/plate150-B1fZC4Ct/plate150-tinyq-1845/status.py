"""Audit the live experiment without taking over any training process."""
import numpy as np, json
from pathlib import Path
from train150 import metrics
from profile150 import ctrl,stock
def rows(name):
    with open(name+'.jsonl') as f:return [json.loads(r) for r in f if r.endswith('}\n')]
m=rows('metrics')
print('latest',m[-1]['phase'],m[-1]['update'],m[-1]['steps'])
print('held-out 40, update / reached 10 / all in target / arm blocked',[(r['update'],r['ten_reached'],r['ten_in_band'],r['arm_blocked']) for r in m if r['phase']=='eval'][-6:])
assert ctrl.LOW[5]<-6 and stock.LOW[5]>-.01
assert len(rows('mounts150'))==288
a=rows('arc32.trials')
base=rows('neutral')[:60]
assert all(x['heights']==y['heights'] for x,y in zip(a,base,strict=True))
with np.load('initial.npz') as b,np.load('last.npz') as f,np.load('j9u64.npz') as p:
    assert all(np.array_equal(p[k],b[k]) for k in p.files if not k.startswith('5.'))
    print('max change in attention query and residual actor per joint',np.max(abs(f['0.q.weight']-b['0.q.weight'])),np.max(abs(f['5.weight'][:6]-b['5.weight'][:6]),axis=1))
for tag in ['arc32','snapshot','recent']:
    p=Path(tag+'.summary.json')
    if not p.exists():continue
    data=rows(tag+'.trials')
    assert all((x['seed'],x['mount'])==(y['seed'],y['mount']) for x,y in zip(data,base,strict=True))
    v=json.loads(p.read_text())
    print(tag,'three, ten, ten in band, blocked, lost grip, reaction moment RMS, joint rates deg/s',
        v['three_in_band'],v['ten_reached'],v['ten_in_band'],v['arm_blocked'],60-v['held'],round(v['load_rms'][0],3),np.round(np.degrees(v['qd_rms']),3))
for r in rows('cross_checked'):
    if r['arm']=='rgb':
        print('RGB',r['weights'],r['seed'],r['heights_cm'],r['blocked'],r['held'])

