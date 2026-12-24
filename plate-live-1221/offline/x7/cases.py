import numpy as np
from pathlib import Path
def cases(lead=.15):
 for f in sorted(Path('data').glob('real*.npz')):
  a=np.load(f);raw=a['raw'];rec=a['rec'];out=a['out'];O=a['O']
  for hit in out[1:]:
   at=hit[0]
   if hit[4]>.025 or max(hit[5:7])>.012:continue
   p=rec[rec[:,0]<=at-lead]
   if not len(p):continue
   z=p[-1];r=raw[int(z[9]-z[10]):int(z[9])].copy()
   r[:,3:6]-=O
   yield f.name[11:15],hit,z,r
def stats(v):
 v=np.array(v)*1000;return [len(v),*np.round(np.percentile(abs(v),[50,90,95,99]),2),round(v.mean(),2),int(sum(abs(v)>.04*1000))]

