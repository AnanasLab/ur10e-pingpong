"""Combine independent physics shards. Compare first 25 returns with the previous run."""
from pathlib import Path
import numpy as np
import json
s=[np.load(f'chunk{i}.npz') for i in range(3)]
orig=np.load('native24.npz')
params=json.loads(Path('chunk0.json').read_text())
ix=[0,1,3]
assert all(np.array_equal(x['initial'],orig['initial']) for x in s)
joined={'initial':orig['initial']}
for key in s[0].files:
    if key=='initial':continue
    result=np.stack([s[i%3][key][ix,i] for i in range(24)],axis=1)
    joined[key]=result
assert np.array_equal(joined['hits'].clip(max=25),orig['hits'][ix])
assert np.allclose(joined['heights'][:,:,:26],orig['heights'][ix],atol=1.e-6,rtol=0.)
assert np.all(joined['alive']==0.)
assert np.all(joined['touches'][joined['hits']==100]==101)
params['args']['chunk']=None
params['args']['out']='native100'
params['profiles']=[params['profiles'][i] for i in ix]
out=[]
for j,prof in enumerate(params['profiles']):
    c=joined['hits'][j,:,0]
    z=joined['heights'][j,:,1:]
    valid=(np.arange(100)[None,:]<c[:,None])&(np.arange(100)[None,:]>=5)
    item=dict(name=prof[0],n=len(c),mean=float(np.mean(c)),median=float(np.median(c)),max=int(max(c)),min=int(min(c)),
              reached={str(i):int((c>=i).sum()) for i in (10,25,50,75,100)},
              pct_inside=round(100*np.mean(np.abs(z[valid]-.3)<=.05),2) if valid.any() else None,
              median_after5_cm=round(float(np.median(z[valid])*100),3) if valid.any() else None,
              all_counts=c.astype(int).tolist())
    print(item)
    out.append(item)
params['summary']=out
np.savez_compressed('native100.npz',**joined)
Path('native100.json').write_text(json.dumps(params,indent=2))
