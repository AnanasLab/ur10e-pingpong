"""Check saved outputs. With --simulate, rebuild the benchmark in memory after sh build.sh."""
import json,sys,csv
import numpy as np
from zone import selected,fk,old,tcp
p,q,r,off=selected()
assert np.allclose(fk(q,off)[0],p)
d=np.load('grid.npz')
h=np.load('gridg.npz')['g']
b=np.load('grid_blade.npy')
assert len(d['k'])==6561 and d['k'].all() and (h>=.01).all() and (b>=[.01,.005]).all()
assert np.allclose(fk(old,tcp)[0],[-.16184347,-.86037831,.44735130],atol=1e-6)
e=json.load(open('edges.json'))
assert all(e[key]=={'':5832} for key in ['x','y','z','tilt'])
k=np.load('dir_valid.npz')['k']
assert k[:,:15].all() and k[:,19].sum()==360
a=np.genfromtxt('audit.csv',delimiter=',',skip_header=1)
assert len(a)==1024 and (a[:,2]<=.75).all() and (a[:,3]<=3).all()
assert (a[:,2]>np.pi/18).sum()==1024 and (a[:,4]>.1).sum()==1017
assert np.all(a[:,1]==np.load('feedback.npz')['y'][:,0])
for s,num in [('demo',100),('flat',3),('loss',11)]:
    rec=np.load(s+'.npz')
    assert rec['t'][-1,7]==num
    assert np.max(abs(fk(rec['q'],off)[0]-p-rec['t'][:,4,None]*[0,0,1]))<1e-7
with open('test.csv') as f: results={v['name']:v for v in csv.DictReader(f)}
if '--simulate' in sys.argv:
    from evaluate import trial,cases
    for case in cases():
        name,count,*_=trial(case)
        assert count==int(results[name]['reached100']),(name,count)
print('Verified',len(results),'scenarios. Center',p,'q',np.degrees(q).round(2),'success',int((a[:,1]>=100).sum()))
