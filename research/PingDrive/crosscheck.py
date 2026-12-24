"""Independent non-networked check. Use original Python planner with exact C++ path guard."""
import json,numpy as np,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'sim'))
import stroke
from rally_probe import *
import rally_probe
from model import Policy

kernel=np.array(json.loads((here/'sim/drive.json').read_text())['weights'])
class Response:
    def __init__(self):
        self.buf=np.tile(feedback(Q,181),(len(kernel),1))
    def step(self,new):
        self.buf[1:]=self.buf[:-1].copy()
        self.buf[0]=new
        return kernel@self.buf

def run_it(variant,n):
    path=here/'sim'/('initial.npz' if variant=='prior' else 'run/selected.npz')
    stroke.LEAD=.07 if variant=='prior' else json.loads((here/'sim/run/config.json').read_text())['lead_s']
    with np.load(path) as data:
        weights={k:data[k].astype(np.float64) for k in data.files}
    class Candidate(Bridge):
        def __init__(self):
            super().__init__()
            self.policy.w=weights
    # The runner is copied from PingBridge/rally_probe.py with a fitted response.
    import calibrated_probe
    calibrated_probe.Bridge=Candidate
    rows=[calibrated_probe.run(seed,True) for seed in range(n)]
    (here/('check-'+variant+'.json')).write_text(json.dumps(rows,indent=2))
    from collections import Counter
    print(variant,Counter(r['returns'] for r in rows),Counter(r['reason'] for r in rows),np.median([r['hits'][1]['up'] for r in rows if len(r['hits'])>=2]))
if __name__=='__main__':run_it(sys.argv[1],int(sys.argv[2]))
