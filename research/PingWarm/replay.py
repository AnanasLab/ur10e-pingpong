"""Replay frozen YOLO outputs with simulated timing. No access to true positions for gating."""
from pathlib import Path
import torch as t, numpy as np, json, csv
from camera import Cameras
from entry_gate import bootstrap

def packets(d):
    c=Cameras('cpu')
    def a(key):return t.tensor(d[key],dtype=t.float32)
    T=a('T')
    T[:,:,:,3]-=t.tensor(json.loads(Path('arm.json').read_text())['zero'])
    rng=t.Generator().manual_seed(4360)
    n=len(T);shape=(n,3)
    unique,ind=np.unique(d['ids'],return_inverse=True)
    def rand():return t.rand(shape,generator=rng)
    flight=(t.rand((len(unique),3),generator=rng)-.5)[ind]
    clocks=t.randn((len(unique),3),generator=rng)[ind]*.0015
    exp=a('at')[:,None]
    delivery=exp+c.delay+.00946558+.03*flight+.05*(rand()-.5)
    ts=exp+clocks+.0005*t.randn(shape,generator=rng)
    return c.pair(a('uv'),t.tensor(d['visible'])&(rand()>.025),T,ts,delivery)

def first(p):
    running=t.zeros(1,1,dtype=t.bool)
    history=t.zeros(1,26,5)
    history[:,:,4]=t.inf
    # Before startup, process only delivered packets and keep the 26 most recent exposures.
    for i in range(1,42):
        now=t.tensor([[i*.016]])
        visible=p[p[:,4]<=now.item()][-26:]
        if len(visible)<3:continue
        history.fill_(0);history[:,:,4]=t.inf
        history[0,:len(visible)]=visible.flip(0)
        _,enable,_=bootstrap(history,now,running,'up')
        if enable.item():return now.item()
    return np.nan

def main():
    d=dict(np.load('arcs.npz'))
    p=packets({k:v for k,v in d.items() if k!='z'})
    rows=[]
    for i in np.unique(d['ids']):
        j=d['ids']==i
        active=first(p[j])
        # Label used only after inference for timing relative to the lowest sampled centre.
        z=d['z'][j]
        idx=z[:23].argmin()
        tm=d['at'][j][idx]
        rows.append([i,z[0],tm,active,(active-tm)*1000])
    with open('results/replay.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','start_z','lowest_sample_s','trigger_s','offset_ms']);w.writerows(rows)
    a=np.array(rows)
    print('total',len(a),'triggered',np.isfinite(a[:,3]).sum(),'premature',(a[:,4]<0).sum(),'delay',np.nanpercentile(a[:,4],[10,50,90]))
    print('starts above .44',len(a[a[:,1]>.44]),np.isfinite(a[a[:,1]>.44,3]).sum())
    print('failed',a[~np.isfinite(a[:,3])])
if __name__=='__main__':main()
