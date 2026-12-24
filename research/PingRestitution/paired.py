"""Cross-check controllers with the stored, disjoint PingWarm evaluation grips."""
import json,sys
import numpy as np,torch as t
from pathlib import Path
from warm import trial
from fast import central
t.set_num_threads(2)
def scenarios():
    e=central(t.tensor(np.random.default_rng(325720).random(400))).numpy()
    yield 'matched',dict(coeff=e)
    yield 'uncorrected',dict(coeff=e,calibrated=False)
    yield 'old',{}
    for r in json.loads(Path('impacts.json').read_text())[:5]:
        ec=r['fit']['e']
        yield f'fixed-{round(1000*ec)}', dict(coeff=ec,edge=False)
def evaluate(label,weights,cases=None):
    folder=Path('replays')/label;folder.mkdir(exist_ok=True,parents=True)
    height=np.random.default_rng(7601).uniform(.44,.50,400)
    out={}
    for name,kw in scenarios():
        if cases and name not in cases:continue
        ret=trial(z=height,seed=1,weights=weights,inspect=True,log=str(folder/name),**kw)
        a=np.load(folder/(name+'.npz'))
        assert not ret['moved_before_hit'] and ret['early']==0
        assert np.isfinite(a['peaks']).sum()==a['count'].sum()
        assert np.isfinite(a['contacts'][:,0,0]).sum()==ret['contact']
        out[name]=ret
        (folder/'summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__': evaluate(sys.argv[1],sys.argv[2],sys.argv[3:])
