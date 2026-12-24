"""Sorbonne Lab, MacPhysics. Simulation plugin scoped to this task. No hardware interface."""
from stock import *
from sorbonne.model import RIG
from xml.etree import ElementTree as ET
from scipy.spatial.transform import Rotation
from contextlib import contextmanager
import mujoco
from collections import deque
DT=.008
R0=np.array([[-1.,0,0],[0,0,-1],[0,-1,0.]])
def vec(a):return ' '.join(map(str,np.asarray(a).ravel()))
def paddle(xml,owners,rigid,k,d):
    root=ET.fromstring(xml)
    A=R0 if rigid else np.eye(3)
    # Use real simulated pads in the free version. Mounted variant is a separate ablation.
    B=root.find(".//body[@name='"+('tool0' if rigid else 'racket')+"']")
    from models import blade_xy,handle_ring
    outline=blade_xy(9)*[1,-1]
    V=np.array([[x,y,z] for z in [-.006,.006] for x,y in outline])
    if not rigid:
        grip=B.find("geom[@name='obj_racket_0']")
        grip.set('size','.014625 .031 .009')
        grip.set('mass','.026')
        for name,rings,mass in [('butt',[-56,-54,-49,-40,-31],.009),('neck',[31,42,50,56],.009),('top',[-31,0,31],.004)]:
            samples=np.vstack([handle_ring(x,24) for x in rings])
            if name=='top':samples[:,0]=np.clip(samples[:,0],-.0141,.0141)
            ET.SubElement(root.find('asset'),'mesh',name=name,vertex=vec(samples))
            ET.SubElement(B,'geom',name=name,mesh=name,type='mesh',mass=str(mass),friction='.57 .0004 .0001',contype='1',conaffinity='1')
            owners[name]='racket' 
    ET.SubElement(root.find('asset'),'mesh',name='oval',vertex=vec(V@A))
    attrs=dict(mass='.123',friction='.57 .0004 .0001',contype='2' if rigid else '1',conaffinity='1',rgba='.75 .075 .05 1')
    ctr=[.001741886,0,.360] if rigid else [0,-.129,0]
    ET.SubElement(B,'geom',name='rubber',mesh='oval',type='mesh',pos=vec(ctr),**attrs)
    if rigid:
        ET.SubElement(B,'geom',name='handle',type='box',size=vec([.014625,.0115,.056]),pos=vec([.001741886,0,.231]),contype='2',conaffinity='1')
        owners['handle']='racket'
    owners['rubber']='blade'
    if k:
        ET.SubElement(root.find('contact'),'pair',geom1='rubber',geom2='obj_ball_0',condim='4',solref=vec([-k,-d]),solimp='.98 .995 .0005 .5 2',solreffriction='.04 1',friction='.45 .45 .0004 .0001 .0001')
    ballbody=root.find(".//body[@name='ball']")
    ET.SubElement(ballbody,'inertial',mass='.0027',pos='0 0 0',diaginertia=vec([.0027*.020**2*2/3]*3))
    return ET.tostring(root,encoding='unicode'),owners
@contextmanager
def compiler(rigid,k,d):
    orig=mj.compile_xml
    def build(*args,**kw):return paddle(*orig(*args,**kw),rigid,k,d)
    mj.compile_xml=build
    try:yield
    finally:mj.compile_xml=orig
class Task:
    def __init__(self,rigid=True,k=237500,d=25,width=.02925):
        self.e=Env(engine='mujoco',quality='off',views=('wrist','left','right'),camera_hz=60,policy_hz=125)
        self.width=width;self.rigid=rigid
        self.spec=[ball()]
        if not rigid:
            self.spec.append(block('racket',P+[0,.129,-.006],size=[.02925,.112,.023],mass=.048))
        e=self.e
        e.reset([])
        self.neutral()
        with compiler(rigid,k,d):
            e.scene.reset(self.spec,e.controller)
        self.backend=e.scene.backend
    def neutral(self):
        c=self.e.controller
        c.reset();c.x=ctrl.target(Q,self.width);c.frames=ctrl.poses(c.x)
        assert not c.guard.path(c.x,c.x)
    def reset(self,xyz=(0,0,.106),vel=(0,0,0,0,0,0)):
        e=self.e; self.neutral()
        e.tick=e.decision=0;e.goal=None;e.path.clear();e.pending.clear();e.timing=[];e.active=set();e.contact_events=[];e.blocked=False
        e.latest=None;e.capture_index=1
        e.scene.pinched=False;e.scene.contacts=set()
        b=self.backend
        e.scene.truth=b.reset(e.scene.specs,e.controller.frames)
        v=b.d.joint('free_ball')
        v.qpos[:3]=P+xyz;v.qvel[:]=vel
        mujoco.mj_forward(b.m,b.d);e.scene.truth=b.state()
        return e.observe()
    def face(self):
        if self.rigid:
            t=self.e.controller.frames['tool0']
            return tool(self.e.controller),t[:3,:3]@R0
        m=self.e.scene.truth['objects']['racket']['pose']
        return m[:3,3]+m[:3,:3]@[0,-.129,.006],m[:3,:3]
    def close(self):self.e.close()
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
def release_test():
    for rigid,w,k in [(True,.02925,0),(True,.02925,237500),(False,.02925,237500),(False,.0285,237500),(False,.02725,237500)]:
        with Task(rigid,k,width=w) as task:
            e=task.e;task.reset()
            z=[];drift=[]
            for i in range(80):
                obs=e.step(Q,w)
                x,v=read(e,'ball')
                z.append(x[2]-P[2]-.02)
                drift.append(task.face()[0]-P)
            print('rigid',rigid,'w',w,'k',k,'face offset after 128/640ms',np.round(np.array(drift)[[15,79]]*1e3,2),'apex after',round(1e3*max(z[20:]),1),'events',e.contact_events[:8],flush=True)
if __name__=='__main__':release_test()
