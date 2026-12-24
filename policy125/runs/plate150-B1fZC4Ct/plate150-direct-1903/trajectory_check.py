"""Diagnostics only, attach to simulated impacts. No observations given to the model."""
import numpy as np,json
import roll150 as w
from winter150 import FACE,Bench
from multiprocessing import Pool
from sys import argv
old=Bench.advance
def logged(self):
    hits=len(self.impacts)
    pos=self.racket.qpos[:3].copy()
    vz=float(self.racket.qvel[2])
    s=old(self)
    if len(self.impacts)>hits and hits>=1:
        row.append([self.impacts[-1]-self.impacts[-2],vz,self.racket.qvel[2],self.control.v[3],(pos[2]-FACE[2])*1000,*np.degrees(self.R[:2,2]),*(1000*(self.ball.qpos[:3]-pos))[:2]])
    return s
Bench.advance=logged
row=[]
def run(seed):
    row.clear()
    r=w.rollout((seed,weights,0.,365,False))[-1]
    return np.array(row),r['heights']
if __name__=='__main__':
    with np.load(argv[1]+'.npz') as z:weights=dict(z)
    if len(argv)>2:
        weights['5.weight'][3,146:148]=list(map(float,argv[2:4]))
        weights['5.bias'][3]=float(argv[4])
    with Pool(5) as pool:
        result=pool.map(run,range(3000000,3000024))
    print("n / period / velocity before and after / v4 ref / z mm / tilt / ball xy mm / apex")
    for j in range(5):
        d=[np.r_[a[j],h[j]] for a,h in result if j<min(len(a),len(h))]
        if d:print(len(d),np.round(np.median(d,axis=0),3))

