"""Dynamic version of the Sorbonne Lab low ping-pong scene, no robot I/O."""
import os, json, numpy as np
from pathlib import Path
import mujoco as mj
from xml.etree import ElementTree as ET
from rig import configure
from task import Task,paddle, P,Q,ctrl
from sorbonne import mj as lab
from sorbonne.model import ARM
from sorbonne.mj import fmt,pose
from scipy.spatial.transform import Rotation
def inverse(T):
    U=np.eye(4);U[:3,:3]=T[:3,:3].T;U[:3,3]=-U[:3,:3]@T[:3,3]
    return U
def torqued(extra=0.):
    configure()
    with Task(False,237500,73,width=.0285) as task:
        c=task.e.controller
        xml,owners=lab.compile_xml(task.backend.cfg,task.e.scene.specs,c.frames,driven=True)
        xml,owners=paddle(xml,owners,False,237500,73)
        rest=c.x.copy();rest[:6]=0
        zero=ctrl.poses(rest)
        start=c.frames
    root=ET.fromstring(xml)
    root.set('model','Sorbonne Lab | UR10e ball return')
    W=root.find('worldbody')
    acts=ET.SubElement(root,'actuator')
    nodes={}
    for b in ARM['bodies']:
        name=b['name'];parent=b['parent']
        body=W.find(f"body[@name='{name}']")
        W.remove(body)
        for tag in ('freejoint','inertial'):body.remove(body.find(tag))
        body.attrib.pop('gravcomp')
        local=inverse(zero[parent])@zero[name] if parent else zero[name]
        body.attrib.update(pose(local))
        for geom in body.findall('geom'):
            geom.set('density','0')
            geom.set('rgba','0.75 0.81 0.87 1' if name.endswith('_link') else '0.2 0.25 0.3 1')
        if b.get('inertia'):
            I=b['inertia'];M=np.array(I['tensor'])
            ET.SubElement(body,'inertial',mass=str(I['mass']),pos=fmt(I['com']),fullinertia=fmt(M[[0,1,2,0,0,1],[0,1,2,1,2,2]]))
        if b.get('index') is not None:
            ET.SubElement(body,'joint',type='hinge',name=b['joint'],axis=fmt(b['axis']),range=fmt(b['limits']),limited='true')
            ET.SubElement(acts,'motor',joint=b['joint'],name='J'+str(b['index']+1),ctrllimited='true',ctrlrange=fmt([-b['effort'],b['effort']]))
        if parent:nodes[parent].append(body)
        else:W.insert(0,body)
        nodes[name]=body
    if extra:
        extra_body=ET.SubElement(nodes['tool0'],'body',name='extra_tool_load',pos='0 0 .11')
        ET.SubElement(extra_body,'inertial',mass=str(extra),pos='0 0 0',diaginertia=fmt([extra*.003]*3))
    # Keep the same collisions and explicit free-body inertia for the ball and racket.
    for name,color in [('obj_ball_0','0.98 0.97 0.94 1'),('rubber','0.78 0.11 0.06 1')]:
        root.find(f".//geom[@name='{name}']").set('rgba',color)
    ET.SubElement(W,'camera',name='rally',pos='1.72 -1.53 1.03',xyaxes='.38 .925 0 -.31 .127 .94',fovy='43')
    root.find('size').set('memory','8M')
    mode=os.getenv('BLADE','rally')
    if mode!='rally':
        from blade import install
        props=install(root,mode,float(os.getenv('DAMP','73')))
        if not extra:
            print(props)
            Path(mode+'-props.json').write_text(json.dumps(props,indent=2))
    model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    d=mj.MjData(model)
    d.qpos[:6]=Q
    d.joint('free_ball').qpos[:3]=P+[0,0,.47]
    mj.mj_forward(model,d)
    worst=0.
    for name,T in start.items():
        worst=max(worst,np.max(abs(T[:3,:3]-d.body(name).xmat.reshape(3,3))),np.max(abs(T[:3,3]-d.body(name).xpos)))
    assert worst<2.e-6 and model.nu==6 and model.nq==20 and model.nv==18, (worst,model.nq)
    key=ET.SubElement(root,'keyframe')
    ET.SubElement(key,'key',name='ready',qpos=fmt(d.qpos),ctrl=fmt(d.qfrc_bias[:6]))
    if not extra:
        Path(mode+'.xml').write_text(ET.tostring(root,encoding='unicode'))
    model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    print('Scene FK max.',worst,'mass',model.body_mass.sum(),'limits',model.actuator_ctrlrange[:,1], 'gravity',d.qfrc_bias[:6], 'dt',model.opt.timestep)
    return model
if __name__=='__main__':
    torqued()
