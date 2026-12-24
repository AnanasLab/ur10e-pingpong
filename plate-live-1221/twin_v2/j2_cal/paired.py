import sys
sys.path.insert(0,'vision49_j2')
sys.path.insert(0,'twin_v2/j2_until')
import diagnose as d,virtual,numpy as np
from pathlib import Path
from multiprocessing import Pool
work=Path(__file__).parent
class Filter(virtual.Ballistic):
 def push(self,*args):
  p=super().push(*args)
  if p is not None:self.results=np.array([p[4]])
  return p
old=d.Source.read
def read(self,t):
 for at,ts,b in old(self,t):yield at,ts,virtual.align(b)
def run(path):
 d.Diagnostic=Filter;d.Source.read=read
 e=np.array(d.run(path))
 return e[:,0] if len(e) else np.empty((0,2))
if __name__=='__main__':
 files=[p for p in (work.parent/'j2_until').glob('s_*.npz') if 'actor' not in p.name]
 with Pool(5) as pool:
  errors=pool.map(run,files)
 for p,e in zip(files,errors):print(p.name,len(e),np.median(e,0).round(1))
 e=np.vstack(errors);print(len(e),np.median(e,0),np.percentile(np.linalg.norm(e,axis=1),[50,95]))
