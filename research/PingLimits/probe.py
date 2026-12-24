"""Paired changes to limits in separate local simulation processes, never the stand."""
import numpy as np,json,os,sys
from lab import Night,one,ctrl,st,pose,goal
from rig import Q,configure
variants={'orig':(3,False),'servo':(6,False),'wide':(6,True),'half':(4.5,True),'plan':(3,True)}
def select(name):
    st.configure(*variants[name])
    ctrl.ACC[:6]=st.ACC

def sweep():
    configure()
    rows=[]
    for name in variants:
        select(name)
        c=ctrl.Controller()
        c.x=ctrl.target(Q,.0285)
        c.frames=ctrl.poses(c.x)
        peaks=[];speeds=[];blocked=0
        for j in range(62*7):
            t=(j%62)/62.
            vz=.35*(1-4*abs(t-.5))
            cmd=goal(c,np.array([0.,0.,vz,0.,0.]))
            c.step(ctrl.target(cmd,.0285))
            p,B,v=pose(c)
            if j>=124:
                peaks.append(v[2]);speeds.append(float(np.abs(c.v[:6]).max()))
            blocked+=int(c.blocked)
        row=dict(name=name,acc=st.ACC,rate=st.RISE,request=.35,period=.496,
                 peak=float(max(peaks)),joint_max=max(speeds),blocked=blocked)
        rows.append(row);print(row,flush=True)
        c.close()
    json.dump(rows,open("speed.json","w"),indent=2)

def paired(part,n):
    os.environ['PING_LOFT']='1'
    m=dict(np.load("cmp-tiny-best.npz"))
    s=Night(0,"")
    with open('pairs%d.jsonl'%part,'w') as f:
        for seed in range(200001+part,200001+n,4):
            for name in ['orig','servo','wide']:
                select(name)
                for contact in ['random','d65']:
                    rec=one(s,seed,contact,name,m,None)
                    print(json.dumps(rec),file=f,flush=True)
    s.ref.close()
    s.task.close()
if __name__=='__main__':
    backup=ctrl.ACC.copy()
    try:
        if len(sys.argv)==1:sweep()
        else:paired(int(sys.argv[1]),int(sys.argv[2]))
    finally:
        ctrl.ACC[:]=backup
