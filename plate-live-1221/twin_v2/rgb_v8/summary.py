import csv,json,numpy as np
from pathlib import Path
d=Path('twin_v2/rgb_v8')
rows=list(csv.DictReader((d/'results.csv').open()))
assert len(rows)==49
old={r['grip']:r for r in csv.DictReader((d.parent/'vision49/results.csv').open())}
err=[];heights=[];spots=[]
for r in rows:
 k=r['grip'];v=np.load(d/(k+'.npz'));o=np.load(d.parent/'vision49'/(k+'.npz'))
 assert np.array_equal(v['incoming'],o['incoming'])
 vs=v['vision'][1:];e=1000*np.linalg.norm(vs[:,21:24]-vs[:,1:4],axis=1);err.extend(e[np.isfinite(e)])
 heights.extend(v['h'][:int(v['n'])]);spots.extend(v['hits'][1:1+int(v['n']),1:3])
print('active',sum(int(r['active']) for r in rows),'ideal',sum(int(r['ideal']) for r in rows),'miss',[(r['grip'],r['active']) for r in rows if int(r['active'])<10])
print('old',sum(int(r['active']) for r in old.values()),'count',len(old))
print('frames',sum(int(r['frames']) for r in rows),'tri',len(err),'err',np.percentile(err,[50,95,99]),'height',np.percentile(heights,[5,50,95]),sum(np.array(heights)>=.25),'outside65',sum(abs(np.array(spots)).max(1)>=.065))
for cam in ['wrist','left','right']:
 print(cam,[sum(int(r[cam+'_'+j]) for r in rows) for j in ['in_frame','correct','miss','wrong_full','outside_det']])
