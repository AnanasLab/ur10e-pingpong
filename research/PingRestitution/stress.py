"""A second independent set of drops. Grips and synthetic correction estimates reused in pairs."""
import limits
from limits import configure,cases
from warm import trial
import torch as t
import numpy as np, sys, json
from pathlib import Path
import fast
def test(label,weights,regime):
    configure(cases[regime])
    folder=Path('stress')/label
    folder.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(3818201)
    ec=fast.central(t.tensor(rng.uniform(0.,1.,400))).numpy()
    outputs={}
    for name,c in [('mix',ec),('e73',.729077112667473),('e69',.692),('e59',.588)]:
        height=rng.uniform(.44,.50,400)
        outputs[name]=trial(z=height,seed=4675,weights=weights,inspect=True,log=str(folder/name),coeff=c,edge=name=='mix')
    (folder/'summary.json').write_text(json.dumps(outputs,indent=2))
if __name__=='__main__':test(*sys.argv[1:])
