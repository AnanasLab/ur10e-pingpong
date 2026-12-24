from playback import Replay,solve
from pathlib import Path
from engine import *
import time
from plate import attach
from backends.stand.jog.motion import feedback
from backends.stand.servo import register
for f in sorted(Path('logs').glob('roll*.npz')):
 d=np.load(f);neutral=d["neutral"]
 mount=attach(neutral,FACE,np.eye(3));neutral=solve(Q,mount)
 src=Replay(d['packets'])
 with closing(Rally(src,neutral,mount)) as run:
    x=feedback(Q,register(.04));run.reset(x)
    dq=np.zeros(6);pos=x[:6].copy()
    speed=0.;peak=0;worst=0;vmax=0
    reason=None
    for i in range(1500):
        run.t=.008*i
        t=time.monotonic()
        try:run.drive(x,dq,(),deadline=t+.008,publish=lambda *a,**kw:True)
        except Exception as e:reason=str(e);break
        worst=max(worst,time.monotonic()-t)
        if run.reason:reason=run.reason;break
        c=run.controller
        # 500 Hz tracking probe. Actual URSim is evaluated separately.
        for _ in range(4):
            dq+=.002*(36**2*(c.x[:6]-x[:6])-2*.8*36*dq)
            x[:6]+=.002*dq
        speed=max(speed,np.linalg.norm(ctrl.jac(ctrl.poses(x))[:3]@dq))
        peak=max(peak,np.linalg.norm(ctrl.jac(ctrl.poses(c.x))[:3]@c.v[:6]))
        vmax=max(vmax,max(abs(dq)))
    print(f,run.calls,run.player.flight,'trip',reason,'speeds',np.round([speed,peak,vmax],3),'ms',round(worst*1000,3))
for f in Path("logs").glob("ursim-*/rally.npz"):
 d=np.load(f)['steps']
 speeds=np.array([np.linalg.norm(ctrl.jac(ctrl.poses(np.r_[q,ctrl.target(Q,WIDTH)[6]]))[:3]@v) for q,v in zip(d[:,3:9],d[:,9:15])])
 req=np.array([np.linalg.norm(ctrl.jac(ctrl.poses(np.r_[q,ctrl.target(Q,WIDTH)[6]]))[:3]@v) for q,v in zip(d[:,15:21],np.diff(d[:,15:21],axis=0)/.008)])
 print(f,speeds.max(),req.max(),abs(d[:,9:15]).max(),len(d))

