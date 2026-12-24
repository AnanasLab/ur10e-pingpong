"""Replay the final policy with alternative controller settings, entirely on CPU."""
import limits
from pathlib import Path
import json
import numpy as np
from paired import scenarios
from warm import trial

def run(folder):
    out=Path(folder)
    out.mkdir(parents=True, exist_ok=False)
    summary={}
    for name,params in {
        'base':(1.,1.,1.,1.,.90), 'base78':(1.,1.,1.,1.,.78),
        'speed78':(1.5,1.,1.,1.,.78), 'high90':(1.5,1.5,1.5,1.5,.90),
        'scale130':(1.3,1.3,1.3,1.3,.78), 'scale140':(1.4,1.4,1.4,1.4,.78),
        'high78':(1.5,1.5,1.5,1.5,.78)
    }.items():
        limits.configure((*params,False,False))
        summary[name]={'settings':params}
        for k,opts in scenarios():
            if k not in ('fixed-729','matched'): continue
            p=out/(name+'_'+k)
            m=trial(z=np.random.default_rng(7601).uniform(.44,.50,400),seed=1,weights='raised/remote/run/best.npz',inspect=True,log=str(p),**opts)
            a=np.load(p.with_suffix('.npz'))
            b=np.load('replays/raised-mid_joint/'+k+'.npz')
            for field in ['height','vxy','ids','central','edge','release','lag']:
                assert np.array_equal(a[field],b[field])
            if name=='high78':
                for field in ('contacts','band','count','peaks'):
                    assert np.array_equal(a[field],b[field],equal_nan=True)
            summary[name][k]=dict(ge10=m['ge10'],stable=m['stable'],h10_cm=float(np.nanmedian(a['peaks'][:,9])*100))
        print(name,summary[name],flush=True)
    (out/'stats.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    import sys
    run(sys.argv[1])
