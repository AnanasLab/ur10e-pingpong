"""Report apparent offsets and high frequency variation in a stationary 5 s trial."""
from pathlib import Path
import numpy as np
from itertools import groupby
root=Path(__file__).parent
s=np.loadtxt(root/'held.csv',delimiter=',',skiprows=1)
assert len(s)==300
mask=(s[:,6]>=100)&np.isfinite(s[:,4:6]).all(1)
def spans(m):
    i=0
    for v,it in groupby(m):
        j=i+len(list(it))
        if v:yield j-i,i,j
        i=j
print('n passing',mask.sum(),'of',len(mask),'longest interval',max(spans(mask),default=None))
# Base frame for the actual wrist orientation differs in azimuth from the original simulation.
a=np.radians(70)
u,v=np.cos(a),np.sin(a)
x=s[:,4:6]@np.array([[u,v],[-v,u]])
for k in [np.ones(len(mask),bool),mask]:
    j=k&np.isfinite(x).all(1)
    if not j.any():continue
    print('n',j.sum(),'median in base',np.round(np.median(x[j],axis=0),3),'per-axis sd',np.round(x[j].std(0),3))
    print('within-frame support',np.percentile(s[j,6],[0,5,50,95,100]))
    print('radius mm',np.round(np.percentile(np.linalg.norm(x[j],axis=1),[0,5,50,95,100]),3))
    print('distance to median, mm',np.round(np.percentile(np.linalg.norm(x[j]-np.median(x[j],axis=0),axis=1),[50,95]),3))
    valid=j[1:]&j[:-1]&(np.diff(s[:,2])==1)
    if valid.any():print('frame-to-frame displacement mm',np.round(np.percentile(np.linalg.norm(np.diff(x,axis=0)[valid],axis=1),[50,95]),3))

