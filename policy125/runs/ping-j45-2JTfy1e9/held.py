import torch as t, learn, json, numpy as np
from pathlib import Path
import matrix,arm
with t.cuda.stream(t.cuda.Stream()):
 for profile,tag in [('short','selected'),('short','hfirm32'),('wrist','selected'),('wrist','hbase32'),('wrist','hfirm32')]:
    arm.profiles[0]=matrix.modes['smoothw' if profile=='wrist' else 'smooth'][0]
    net=learn.net(tag+'.npz')
    for test in ['field','random','wide']:
        init,x=learn.measure(net,8192,780544,test)
        dest='test-'+profile+'-'+tag+'-'+test+'.npz'
        np.savez_compressed(dest,initial=init,x=x)
        ref=np.load('test-short-selected-'+test+'.npz')['initial']
        assert np.array_equal(ref,init)
        print(json.dumps(dict(profile=profile,tag=tag,mode=test,**learn.summary(x))))
