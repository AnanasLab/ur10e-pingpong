"""Estimate passive apparent restitution of a freely gripped racket in Sorbonne Lab."""
import numpy as np
from rig import configure
from task import Task, P, Q
import mujoco as mj
def drop(task,damping,h):
    task.reset([0,0,h+.02])
    b=task.backend
    m,d=b.m,b.d
    m.pair_solref[-1,1]=-damping
    j=d.joint('free_ball')
    # capture minimum and maximum vertical speed around the first contact.
    v=[]
    for i in range(195):
        d.qvel[:b.nv]=0
        j.qvel[:3]*=1-.1117*np.linalg.norm(j.qvel[:3])*.002
        mj.mj_step(m,d)
        v.append(j.qvel[2])
    return max(v)/-min(v)
if __name__=='__main__':
    configure()
    with Task(False,237500,65,width=.0285) as task:
        for damping in (71,72,73,74,75,76,77,78):
            h=np.linspace(.225,.48,40)
            vs=[drop(task,damping,z) for z in h]
            print(damping,np.round(np.percentile(vs,[0,10,50,90,100]),5),np.mean(vs))
            if damping==77:
                np.savetxt("passive.csv",np.column_stack((h,vs)),delimiter=",",header="height_m,e",comments="")
