"""Fresh stratified plant ensemble, constant parameters over a rally, independent of policy."""
import numpy as np, runpy,plant,sys
from pathlib import Path
out=sys.argv[sys.argv.index('--out')+1]
rng=np.random.default_rng(216712)
def draw(lo,hi,n):
    return lo+(hi-lo)*(rng.permutation(n)+rng.random(n))/n
rates=np.r_[draw(.78,.89,8),draw(.89,1.,8),draw(1.,1.12,8)]
zeta=np.concatenate([draw(.92,1.08,8) for _ in range(3)])
np.savetxt(out+'-drives.csv',np.c_[rates,zeta],delimiter=',',header='wn_scale,zeta_scale',comments='')
original=plant.Plant.__init__
created=[]
def init(self,*a,**kw):
    i=len(created);created.append(i)
    kw['speed']=rates[i]
    original(self,*a,**kw)
    self.kd*=zeta[i]
plant.Plant.__init__=init
runpy.run_path('rally.py',run_name='__main__')
assert len(created)==24
