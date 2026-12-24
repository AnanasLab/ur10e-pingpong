"""One simulated wrist roll about the handle, from rest, without hitting a ball."""
import numpy as np, mujoco as mj
from task import Task,ctrl
from rig import configure,Q,P
from sorbonne.model import STAND
from pathlib import Path
def run(sign=1):
    configure()
    with Task(False,width=.0285,d=25) as task:
        e=task.e;c=e.controller
        o=task.reset([.43,.26,.06]);b=task.backend
        m=b.m;d=b.d
        guard=np.array([i for i,k in enumerate(b.owner) if k.startswith(('Clear_span','guard_','Printed_corner'))])
        bat=np.array([i for i,k in enumerate(b.owner) if k in ('blade','racket')])
        assert len(guard) and len(bat)
        nearest=[];a=[]
        q=Q.copy();q[5]+=sign*np.pi
        if np.any(q<ctrl.MIN[:6]) or np.any(q>ctrl.MAX[:6]):return
        for _ in range(32):o=e.step(Q,.0285)
        initial=task.face()[1].copy()
        for j in range(640):
            o=e.step(q,.0285)
            face,R=task.face()
            theta=np.degrees(np.arccos(np.clip(initial[:,2]@R[:,2],-1,1)))
            dist=min(mj.mj_geomDistance(m,d,int(i),int(k),.15,None) for i in bat for k in guard)
            a.append([(j+1)*.008,o['q'][5],o['dq'][5],theta,dist,e.scene.pinched,c.blocked,*face])
            if c.blocked or (abs(o['q'][5]-q[5])<1e-9 and abs(o['dq'][5])<1e-8):break
        a=np.array(a)
        print('sign',sign,'ticks',len(a),'end',a[-1], 'min gap',a[:,4].min(),'at',a[a[:,4].argmin(),0],'max speed',abs(a[:,2]).max(),'min pinched',a[:,5].min(),'first 179',a[a[:,3]>=179,0][:1],flush=True)
        np.savetxt(f'flip{sign}.csv',a,delimiter=',',header='time_s,q6_rad,dq6_rad_s,blade_rotation_deg,gap_to_rim_m,pinched,blocked,x,y,z',comments='')
if __name__=='__main__':
    print('rim', max(np.max(np.array(g['vertices'])[:,2]) for k in STAND if k.startswith(('Clear_span','guard_','Printed_corner')) for g in STAND[k]))
    for sign in (1,-1):run(sign)
