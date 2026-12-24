from pathlib import Path
import signal,sys,time,json
import numpy as np
from jog.stand import exclusive,still,opening
from jog.motion import Planner,feedback,OFFSET
H=Path.home()
D=Path(__file__).resolve().parent
sys.path.insert(0,str(H/'basketball'))
sys.path.append(str(H/"basketball"/"deps"))
from basketball_policy import robot
from basketball_policy.model import fk,pose,vec
from basketball_policy.pinch import gap,check as pinch
from basketball_policy.vision import check
home=np.array([1.28998768,-1.66520085,1.69343597,-1.59341588,-1.56306726,-0.31848413])
goal=np.array([1.441150725294472,-1.1987331831115267,2.1867265656148955,-0.989540358048443,1.444939658663925,-3.136147307063344])
stops=[d/'STOP' for d in (H,H/'basketball',H/'chess-play',H/'sorbonne-sim',H/'sorbonne-sim/results/exposure-d415',H/'sorbonne-sim/results/ceiling-d405',D,D.parent,D.parent.parent)]
def abort(signum,frame):raise InterruptedError('interrupted')
for sig in [signal.SIGHUP,signal.SIGINT,signal.SIGTERM]:signal.signal(sig,abort)
until=time.monotonic()+160
def guard():
    check(time.monotonic()<until and not any(f.exists() for f in stops),'stop requested or timeout')
def current(q):
    guard()
    robot.ready()
    r=robot.state()
    robot.verify(r,q,OFFSET)
    return r
def plan(start,pos,p):
    d,bad=pinch([start,goal])
    check(not bad,str(bad))
    problem=p.g.path(feedback(start,pos),feedback(goal,pos))
    check(not problem,problem)
    pts=np.linspace(start,goal,25)
    batch=[]; stats=[]
    for a,z in zip(pts,pts[1:]):
        qs=np.linspace(a,z,49)
        t=np.array([vec(fk(q)[0]@pose(OFFSET)) for q in qs])
        ds=np.max(abs(z-a))
        gain=np.max(np.linalg.norm(np.diff(t[:,:3],axis=0),axis=1))*48/ds
        v=min(.064,.044/max(gain,.01))
        arc=np.max(np.linalg.norm(t[:,:3]-np.linspace(t[0,:3],t[-1,:3],49),axis=1))
        check(ds<.14 and arc<.00135 and v*gain<.048 and 0<v<=.064,('speed/arc',v,ds,arc))
        for q in qs[::3]:
            st,sl=p.g.inspect(feedback(q,pos),.25)
            check(st>.05 and sl>.015,('clearance',st,sl))
            stats.append((st,sl,arc,v*gain))
        batch.append((v,dict(q=qs,start=t[0],goal=t[-1],seconds=4.8)))
    print('checked',len(batch),'pinch mm',d,'stand/self min and arc/speed max',np.min(stats,0)[:2],np.max(stats,0)[2:])
    print('TCP',t[-1])
    check(np.linalg.norm(t[-1,:3]-[.101742,-.9105,.154])<.001,'target')
    return batch
def log(event,**r):
    if event=='telemetry':
        guard()
        check(gap(r['q'])>33 and max(abs(r['v']))<.085,'wrist/speed')
        st,sl=p.g.inspect(feedback(r['q'],pos),.25)
        check(st>.045 and sl>.014,'clearance')
    out.write(json.dumps(dict(event=event,time=time.time(),**r),default=lambda v:v.tolist())+'\n')
def move():
    dr=robot.Driver(current(batch[0][1]['q'][0]),guard,log)
    for i,(v,e) in enumerate(batch,1):
        a,z=e['q'][0],e['q'][-1]
        guard()
        dr.command(a,f'movej({z.tolist()},a=0.085,v={v:.6f},t=0,r=0)',e)
        r=current(z)
        log('settled',segment=i,**r)
        print('settled',i,'tcp mm',np.round(r['tcp'][:3]*1000,1))
    final_pos,row=opening()
    r=current(goal)
    log('verified',pos=final_pos,**r)
    print('verified',final_pos,p.measure(feedback(row['q'],final_pos))['width'],r)
    check(abs(final_pos-pos)<=2,'opening changed')
if __name__=='__main__':
    check(sys.argv[1:] in (['--check'],['--position-once']),'mode')
    live=sys.argv[1]=='--position-once'
    with exclusive():
        p=Planner()
        try:
            current(home)
            pos,row=opening() if live else (2,still())
            check(0<=pos<=4,'opening')
            r=current(home)
            batch=plan(r['q'],pos,p)
            if live:
                with (D/'position.jsonl').open('x',buffering=1) as out:
                    log('start',pos=pos,**r)
                    move()
        finally:
            p.close()
