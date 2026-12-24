from contextlib import closing
from backends.stand.servo import Servo
from backends.stand.jog.motion import feedback
from plate import Q,ctrl,arm_profile
import numpy as np, gc

class ApproachServo(Servo):
    """Same joint coordinates as rally, empty hand and stock approach dynamics."""
    def __init__(self):
        self.controller=arm_profile().Controller()
        self.g=self.controller.guard

MID=np.radians([87,-65,100,4,-15,105])
def approach(connect,pos,q,log):
    with closing(ApproachServo()) as arm:
        # Keep the axes away from the narrow forearm/wrist crossing.
        x=feedback(q,pos);dest=feedback(Q,pos)
        issue=arm.g.path(x,x)
        if issue:raise RuntimeError('Подвод заблокирован в исходной позе · '+issue)
        direct=not arm.g.path(x,dest)
        points=[Q] if direct else [MID,Q]
        start=q
        timed=[]
        t=0.
        for point in points:
            dist=np.max(abs(point-start))
            t+=max(1.,np.ceil(1.875*dist/.50),np.ceil(np.linalg.norm(ctrl.tcp(feedback(start,pos))[:3,3]-ctrl.tcp(feedback(point,pos))[:3,3])*12.))
            timed.append((t,point,0.))
            start=point
        arm.prepare(q,pos,Q,timed)
        print(f'Подвод {t:.1f} с, углы в градусах',np.degrees(np.array(points)).round(1))
        samples=[]
        gc.collect();gc.disable()
        try:
            return arm.execute(connect,pos,lambda:None,lambda r:samples.append([r['t'],r['speed'],*r['q'],*r['v']]))
        finally:
            gc.enable()
            np.save(log/'approach.npy',np.array(samples))

