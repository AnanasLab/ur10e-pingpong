"""Fresh starts for paired comparison, including the transition region."""
from pathlib import Path
import numpy as np, json,torch as t,sys,learn,os
with t.cuda.stream(t.cuda.Stream()):
 for key in sys.argv[1:]:
    a=key.split('u')[0].removeprefix('old').removeprefix('j')
    os.environ['J45']=a
    m=learn.net(key+'.npz')
    for s,band in [('field',1.),('field',.9),('field',.85),('field',.8),('random',1.)]:
        learn.BAND=band
        init,x=learn.measure(m,4096,841025,s,cap=20)
        dest=f'hold-{s}-{band}-{key}.npz'
        if key!='old6':
            assert np.array_equal(init,np.load(f'hold-{s}-{band}-old6.npz')['initial'])
        np.savez_compressed(dest,initial=init,x=x)
        h=x[:,21:36]
        stable=(abs(h-.30)<=.05).all(1)&(x[:,0]>=20)
        print(json.dumps(dict(model=key,mode=s,band=band,ge20=int((x[:,0]>=20).sum()),stable20=int(stable.sum()),**learn.summary(x))),flush=True)
