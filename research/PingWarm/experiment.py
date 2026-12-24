"""CPU simulation only. No real devices and no GPU."""
import numpy as np, torch, json
from pathlib import Path
from warm import trial
if __name__=='__main__':
    torch.set_num_threads(2);folder=Path('results');folder.mkdir(exist_ok=True)
    out={}
    def run(key,**kw):
        out[key]=trial(log=str(folder/key),**kw)
        (folder/'summary.json').write_text(json.dumps(out,indent=2))
    for m in ['legacy','up','either']:
        run('mixed_'+m,mode=m,z=None,wait=False)
    for m in ['up','either','still']:
        run('base_'+m,mode=m)
    for z in [.44,.45,.50,.55,.60]:
        run('z'+str(round(100*z)),z=z)
    h=np.random.default_rng(7601).uniform(.44,.50,400)
    for name,kw in [('held',{}),('no_calibration',dict(calibrated=False)),('fast',dict(side_velocity=2.)),
                    ('wide',dict(radial=2.)),('gentle',dict(side_velocity=.5))]:
        run(name,seed=1,z=h,**kw)
