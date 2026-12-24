"""Paired RGB validation of existing policy in native Sorbonne Lab. No robot IO."""
from drive_bench import free,msg,mp,sp,np,clock,json
from native_check import Validate,action
from native_size import configure_mode
from rig import P,NAMES
from design import schedules
from simworker import read
import os,csv,sys
class Trial(Validate):
    def reset(self):
        if hasattr(self,'queue'):
            self.oldqueue=self.queue
        super().reset()
    def ingest(self,det):
        t=self.tt*.008
        # Draw for all cameras even on misses. Same sequence across both viewpoints.
        noise=self.jitter.uniform(-25,25,3)
        ts=self.t0+self.jitter.normal(0,.0005,3)
        du=self.bias+self.jitter.normal(0,.25,(3,2))
        keep=self.jitter.random(3)>.025
        for j,name in enumerate(NAMES):
            u,v,conf=det[j]
            if conf<.25 or not keep[j]:continue
            row=dict(camera=name, exposure_s=t+ts[j],u=u+du[j,0],v=v+du[j,1],confidence=conf,touches_edge=False)
            self.tracker.add(row,t+.001*(self.base[j]+noise[j]+9.46558),self.poses[name])
def collect(i,c,rep):
    mode=['low','raised'][i%2]
    configure_mode(mode)
    s=Trial(i,"full")
    with np.load('kin-projection-48.npz') as f: m=dict(f)
    c.send('ready')
    for k in range(rep):
        seed=100001+i//2+4*k
        s.start("rgb")
        s.seq=seed
        s.reset()
        s.jitter=np.random.default_rng([seed,8989])
        s.bias=s.jitter.normal(0,.45,(3,2))
        s.t0=s.jitter.normal(0,.0015,3)
        x=s.features()
        start_z=float(read(s.env,'ball')[0][2]-P[2])
        first=None
        for j in range(384):
            if first is None and not s.task.touch and x[14]>0: first=s.tt
            a=action(m,x,s)
            x,_,done=s.step(a,c)
            if done or len(s.task.touch)>=6: break
        h=s.previous if done else [float(h[0]) for h in s.task.touch]
        q=s.oldqueue if done else s.queue
        # Queue timestamp at the start of the first of two low-level ticks.
        start=first*.008 if first is not None else None
        arrived=False
        if first is not None and h:
            # Was any packet computed with fresh tracking scheduled in time?
            # This is not yet a measure of how much the face moved.
            arrived=any(np.ceil(a/8)*.008<h[0] for _,a in q.history[first:first+2])
        dt=np.diff(h)
        row=dict(mode=mode,seed=seed,z0=start_z,first_s=start,cmd_nominal_ms=schedules(seed,'random')[3],
            lead70=int(bool(h) and first is not None and start+.070<=h[0]),on_time=int(arrived),hits=len(h),
            flights=int(sum(dt>=.20)),loss_short=int(bool(len(dt)) and dt[-1]<.20),blocked=s.blocks,
            timed_out=int(not done and len(h)<6),ticks=j+1,times_s=h)
        c.send(row)
    c.send('done')
    s.task.close()
def main(rep):
    os.environ['PING_LOFT']='1'
    with open("crops.bin","wb") as f: f.truncate(32*3*320*320*3)
    ctx=mp.get_context("forkserver")
    cs={}; ps=[]; p=None
    with open('closed.jsonl','w') as log:
        try:
            p=sp.Popen(["bash","gpu.sh","learner.py"],stdin=sp.PIPE,stdout=sp.PIPE)
            assert p.stdout.readline().strip()==b"loaded"
            assert msg(p,"init 8 64 1")=="ready"
            for i in range(8):
                assert free()[0]>3400
                c,b=ctx.Pipe()
                w=ctx.Process(target=collect,args=(i,b,rep),daemon=True)
                w.start()
                b.close(); ps.append(w); cs[i]=c
                assert c.poll(90) and c.recv()=='ready'
            start=clock(); n=0
            while cs:
                for i,c in list(cs.items()):
                    val=c.recv()
                    while isinstance(val,dict):
                        log.write(json.dumps(val)+'\n')
                        log.flush()
                        n+=1
                        if n%8==0: print(n,round(clock()-start,2),'s',flush=True)
                        val=c.recv()
                    if val=='done': del cs[i]
                    else: assert val==1
                if not cs:break
                y=msg(p,'detect',length=72).reshape(8,3,3)
                for i,c in cs.items(): c.send(y[i])
            assert n==8*rep
        finally:
            for c in cs.values():c.close()
            for w in ps:w.join(3)
            if p:
                p.stdin.close()
                p.wait(timeout=15)
if __name__=='__main__': main(int(sys.argv[1]) if len(sys.argv)>1 else 16)
