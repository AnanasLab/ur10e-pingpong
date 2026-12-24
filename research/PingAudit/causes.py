"""Paired tests in Sorbonne Lab. Native grip, tracking with synthetic pixels. No RGB here."""
import os,sys,csv
import numpy as np
from simworker import Scene, P, read
from checked_policy import action,Validate
from design import release
import simworker

class Track(Validate):
    condition='all'
    def reset(self):
        self.last_trace=getattr(self,'trace',[])
        self.trace=[]
        def draw(i):
            u=release(i)
            if self.condition in ('no_vxy','vertical'): u[7:9]=0
            if self.condition in ('no_spin','vertical'): u[10:12]=0
            if self.condition in ('center','vertical'): u[4:6]=0
            return u
        simworker.release=draw
        super().reset()
    def features(self):
        x=super().features()
        p,v=read(self.env,'ball')
        self.trace.append((self.tt*.008,float(x[14]),p-P,v,self.task.face()[0]-P))
        return x

def run(part,workers,n):
    os.environ['PING_LOFT']='1'
    # No pixels rendered, anonymous array substitutes for the unused crop file.
    orig=simworker.np.memmap
    simworker.np.memmap=lambda *a,**kw: np.zeros((1,3,320,320,3),dtype='uint8')
    try: s=Track(0,"")
    finally:simworker.np.memmap=orig
    with np.load("kin-projection-48.npz") as f:m=dict(f)
    rows=[]
    for seed in range(100001+part,100001+n,workers):
        for label in ['all','no_vxy','center','no_spin','vertical','no_network']:
            s.condition=label
            s.start("proxy")
            s.seq=seed
            s.reset()
            x=s.features()
            for j in range(384):
                x,_,done=s.step(action(m if label!='no_network' else {},x,s),None)
                if done or len(s.task.touch)>=6:break
            trace=s.last_trace if done else s.trace
            h=s.previous if done else [float(e[0]) for e in s.task.touch]
            dt=np.diff(h)
            early=any(a[1]>0 and a[0]+.070<=h[0] for a in trace) if h else False
            apex=max((a[2][2] for a in trace if h and h[0]<a[0]<(h[1] if len(h)>1 else 1)),default=-1)
            rows.append(dict(seed=seed,case=label,hits=len(h),flights=int(sum(dt>=.20)),
                 short=int(bool(len(dt)) and dt[-1]<.20),blocked=s.blocks,first=int(early),
                 censored=int(not done and len(h)<6),first_apex=apex,steps=j+1))
    s.task.close()
    with open('factor'+str(part)+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
