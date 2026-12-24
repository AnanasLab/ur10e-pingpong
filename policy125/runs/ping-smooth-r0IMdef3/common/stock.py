"""Only the neighboring Sorbonne Lab simulation. No Station, real arm or socket code."""
import numpy as np, json, time
from pathlib import Path
from sorbonne_control import Env
from sorbonne_control import control as ctrl
from sorbonne.model import sphere,block,gap,cameras
from sorbonne import mj
P=np.array([0.,-1.12,.405])
Q=np.radians([74.6263023,-79.3079987,106.73244046,-27.57489494,74.67704705,-179.61108231])
OFF=np.array([.001741886,-.006,.36])
def tool(c):
    f=c.frames['tool0'];return f[:3,3]+f[:3,:3]@OFF
def ball(h=.086):
    return sphere('ball',P+[0,0,h+.02],radius=.020,mass=.0027)
def board():
    return block('blade',P-[0,0,.006],size=[.152,.158,.012],fixed=True)
def read(e,name):
    k=e.scene.truth['objects'][name]
    return k['pose'][:3,3],k['velocity'][:3]
def drop(e,h=.086):
    e.reset([board(),ball(h)])
    trace=[]
    for j in range(70):
        e.advance()
        x,v=read(e,'ball')
        trace.append([e.tick*.008,x[2]-P[2]-.020,v[2]])
    a=np.array(trace)
    if not e.contact_events:raise ValueError('no contact')
    i=e.contact_events[0][0]-1
    return [h,a[i,0],a[i-1,2],a[i:,2].max(),a[i+1:,1].max(),len(e.contact_events)]
if __name__=='__main__':
    print('source',ctrl.__file__,flush=True)
    with Env(engine='mujoco',quality='off',policy_hz=125) as e:
        print('spec',e.scene.cfg,flush=True)
        for h in [.06,.086,.11]:
            print('drop',drop(e,h),flush=True)
        print('start',e.reset(),flush=True)
        for t in [Q,Q+np.array([0,0,0,0,0,2*np.pi])]:
            if abs(t[-1])>6.28:continue
            try:
                e.follow_trajectory([(8.,t,.02925)])
                print('planned',len(e.path))
                e.advance(len(e.path));print('final',e.observe(),tool(e.controller));break
            except Exception as ex:print('approach rejected',repr(ex))
