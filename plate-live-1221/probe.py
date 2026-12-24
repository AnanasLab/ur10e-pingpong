from sorbonne_control import control as c
from sorbonne.proximity import compile_xml,Config,last,fk,Q0
from contextlib import closing
import numpy as np
with closing(c.Guard()) as g:
 start=c.HOME.copy();target=c.target(np.load('qwin.npy'),.14)
 for v in [0,.15,.35,.5,.75,1]:
  a=start+v*(target-start)
  for w in [0,.1,.25,.5,.75,.9,1]:
   b=a.copy();b[4:]=start[4:]+w*(target[4:]-start[4:])
   if not g.path(start,b) and not g.path(b,target):
    print(v,w,np.degrees(b).round(2),np.round(1000*np.min([g.inspect(x,.1) for A,B in [(start,b),(b,target)] for x in np.linspace(A,B,85)],axis=0),2))
 xml,owners=compile_xml(Config(engine="mujoco",robot=True),{},last(fk(Q0,0)),limits=True)
 i=xml.find('name="tool0"');print(xml[i-45:i+320],[(k,u) for k,u in owners.items() if u=='tool0'])
 print([a for a in c.ARM["ignored_self"] if "tool0" in a])
