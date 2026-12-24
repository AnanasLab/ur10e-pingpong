"""Check the packaged runs and the start condition independent of simulator termination."""
from pathlib import Path
import numpy as np, torch as t, json
from entry_gate import bootstrap
t.set_num_threads(2)
def check():
    res=json.loads(Path('results/summary.json').read_text())
    for name,row in res.items():
        f=dict(np.load('results/'+name+'.npz'))
        assert (f['count']>=10).sum()==row['ge10']
        assert (f['band']==5).sum()==row['stable']
        if name not in ['mixed_legacy','mixed_either','base_either']:
            assert not ((f['enable']<f['first'])|(f['moved']<f['first'])).any()
            assert not (np.isnan(f['first'])&np.isfinite(f['enable'])).any()
    f=np.load('results/base_up.npz')
    assert f['offscreen'].all() and (f['enable']>f['first']).all()
    z=np.load('results/fast.npz');miss=np.isnan(z['first']); assert miss.sum()==87
    # Negative controls continue past the hypothetical contact time.
    t.manual_seed(911)
    n=400;time=t.arange(60)[None,:]*.016
    examples={'miss':.45-4.905*(time-.10).clamp(min=0)**2,
              'stationary':.12+0*time,'rising':.04+1.5*time}
    for name,height in examples.items():
        hist=t.zeros(n,26,5);hist[:,:,4]=t.inf
        enabled=t.zeros(n,1,dtype=t.bool)
        for tm,z in zip(time[0],height[0]):
            pt=t.randn(n,5)*.002
            pt[:,2]+=z
            pt[:,3]+=tm
            pt[:,4]=tm+.06+.06*t.rand(n)
            pt[:,4].masked_fill_((pt[:,2]<.02)|(pt[:,2]>.37)|(t.rand(n)<.04),t.inf)
            hist=t.cat((pt[:,None],hist[:,:-1]),1)
            _,launch,_=bootstrap(hist,tm.expand(n,1),enabled,'up')
            enabled|=launch
        print(name,int(enabled.sum()),'/',n)
        assert not enabled.any()
    print('ok')
if __name__=='__main__':check()
