"""Execute one stroke through the existing Sorbonne session. No default hardware target."""
import argparse,socket,time,json,gc
import numpy as np
from pathlib import Path
from jog.executor import session
from jog.motion import feedback
from adapter import Bridge,Replay,Q,D

def simulate(io):
    def connect(port):
        s=socket.socket(socket.AF_UNIX)
        s.settimeout(2)
        s.connect(str(io/str(port)))
        return s
    return connect

def run_controller(connect, pos, planner, control, report, observe):
    """The same servo session for real-time observations and dry calibration."""
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        return session(connect, pos, control, report, planner=planner, observe=observe)
    finally:
        if enabled:
            gc.enable()


def warmup(planner, pos):
    x = feedback(Q, pos)
    planner.reset(x)
    planner.drive(x, np.zeros(6), (0., [0., 0., .2, 0., 0., 0., 0., 0., .3, .07, 1.]))
    planner.reset(x)


def sample(r):
    return [r['t'], r['speed'], float(max(abs(r['v']))), r['ack'], r['state'], bool(r['running'])]


def decision(planner, r, goal, why):
    return dict(t=r['t'], q=r['q'].tolist(), dq=r['v'].tolist(), tcp=r['tcp'].tolist(),
                speed=r['speed'], seq=r['ack']+1, goal=goal.tolist(), index=planner.calls, why=why,
                action=planner.policy.prev[0].tolist(),
                command=None if planner.cmd is None else planner.cmd.tolist())


def execute(connect,pos,source,dest,*,hardware=False,timeout=1.4,return_end=False):
    planner=Bridge()
    log=[]
    speeds=[]
    end=None
    braking=None
    def control(r,t):
        nonlocal braking
        if t>timeout or (D/'STOP').exists() or (D.parent.parent/'STOP').exists() or (Path.home()/'STOP').exists():
            raise RuntimeError('Cancelled or stroke timed out')
        if braking is None:
            packet=source(r,t)
            if packet is not None:return packet
            braking=t
        if t-braking>.16 and np.max(abs(planner.controller.v))<1e-6:
            return None
        return "brake"
    def report(r,x,goal,why):
        log.append(decision(planner, r, goal, why))
    def observe(r):
        speeds.append(sample(r))
    try:
        warmup(planner, pos)
        end = run_controller(connect, pos, planner, control, report, observe)
    finally:
        planner.close()
        summary=dict(hardware=hardware,decisions=planner.calls,steps=len(log),samples=len(speeds),
                     peak=max((s[1] for s in speeds),default=0),
                     stopped=end is not None and not end['running'] and np.max(abs(end['v'])).item()<=.001)
        print(summary,flush=True)
        with dest.open('x') as f:json.dump(dict(summary=summary,log=log,rtde=speeds),f)
    if planner.calls==0:raise RuntimeError("No active observations")
    if return_end:
        return summary, dict(end, last_goal=np.asarray(log[-1]['goal']))
    return summary

def main():
    args=argparse.ArgumentParser()
    args.add_argument('--ursim',type=Path,required=True)
    args.add_argument('--output',type=Path,required=True)
    a=args.parse_args()
    if not all((a.ursim/str(p)).is_socket() for p in (30002,30004)):raise ValueError('URSim sockets required')
    for i in range(1,6):
        time.sleep(.4)
        if i>1:
            # Only the Unix socket relay inside the isolated emulator. Never run on the stand.
            with simulate(a.ursim)(30002) as sock:
                sock.sendall(("def reset_sim():\n  movej("+str(Q.tolist())+",a=0.5,v=0.15)\nend\n").encode("ascii"))
            time.sleep(1.8)
        r=execute(simulate(a.ursim),175,Replay(i),a.output/f'trial{i}.json')
        assert r['stopped'] and r['decisions']>=12 and 0.001<r['peak']<.097
if __name__=='__main__':main()
