from stock import *
from task import Task
Q[:]=np.load('qwin.npy'); P[:]=[.1,-1.03,.157]
with Task(False,width=.0396) as t:
 print(t.e.controller.x)
 print(t.e.controller.frames['left_inner_finger_pad'])
 print(t.e.controller.frames['tool0'])
 t.reset()
 print(t.e.scene.backend.m.nq)
