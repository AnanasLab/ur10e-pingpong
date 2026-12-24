"""One supervised replay of drop 4, with short, separately verified indexing moves."""
import json, sys, signal, time, uuid
from copy import copy
import numpy as np
from adapter import D,Q,Replay,Planner,feedback,vector,START_TOL
from execute import session,execute,simulate
import stand as s

RETURN_STEPS = 100  # 0.8 s at 125 Hz
END=Q+np.array([.01033694,-.01097474,.00423979,.01521071,.01020701,.00838018])
def dist(a,b=Q):return np.max(abs(np.asarray(a)-b))
def valid(q):
    if not np.isfinite(q).all() or min(dist(q),dist(q,END))>START_TOL:
        raise RuntimeError('Ожидалась исходная или конечная поза взмаха 4')
def inspect(r):
    valid(r['q'])
    s.check_idle(r)

class Return(Planner):
    def reset(self,x):
        valid(x[:6])
        super().reset(x)
        self.start=x.copy()
        self.n=0
    def drive(self,x,dq,keys,*,deadline=None,publish=None):
        c=self.controller
        if dist(x[:6])>.021 or dist(x[:6],c.x[:6])>.008:
            raise RuntimeError('Return tracking error')
        why=c.braking_path(x,vector(np.r_[dq,0.]))
        if why:raise RuntimeError(why)
        p=copy(c)
        z=min(1.,(self.n+1)/RETURN_STEPS)
        target=self.start.copy()
        target[:6]+=(Q-target[:6])*z*z*(3-2*z)
        p.step(target,deadline=deadline)
        if p.why or abs(p.x[6]-self.start[6])>1e-10 or dist(p.x[:6])>.021:
            raise RuntimeError(p.why or 'Return envelope')
        goal=self._checked_goal(x,p)
        if deadline is not None and time.monotonic()>=deadline:raise TimeoutError('Return deadline')
        if publish is not None and not publish(goal,deadline=deadline):raise TimeoutError('RTDE deadline')
        c.commit(p.v,p.why)
        self.n+=1
        return goal

def preview(r,pos):
    inspect(r)
    if dist(r['q'])<=START_TOL:return r
    p=Return()
    try:
        x=feedback(r['q'],pos)
        p.reset(x)
        for i in range(RETURN_STEPS):p.drive(p.controller.x,p.controller.v[:6],True)
        if dist(p.controller.x[:6])>START_TOL:raise RuntimeError('Return failed preview')
        return dict(r,q=p.controller.x[:6].copy())
    finally:p.close()

def index(connect,pos,path):
    p=Return()
    rows=[]
    def control(r,t):
        if s.stopped() or t>1.8:raise RuntimeError('STOP or timeout')
        # End after the last target is acknowledged. session() verifies rest.
        if p.n>=RETURN_STEPS and r['ack']==last_seq:return None
        return True
    last_seq=None
    def report(r,x,g,why):
        nonlocal last_seq
        last_seq=r['ack']+1
        rows.append([r['t'],r['speed'],r['q'].tolist(),g.tolist()])
    try:
        end=session(connect,pos,control,report,planner=p)
        s.check(end)
    finally:
        p.close()
        with path.open('x') as f:json.dump(rows,f)

def cycle(connect,pos,r,base,hardware):
    def guard(row,t):
        if s.stopped():raise RuntimeError('STOP')
        return source(row,t)
    source=Replay(4)
    if dist(r['q'])>START_TOL:index(connect,pos,base.with_suffix('.before.json'))
    out,end=execute(connect,pos,guard,base.with_suffix('.json'),hardware=hardware,return_end=True)
    if not out['stopped'] or not source.complete or s.stopped():raise RuntimeError('Incomplete stroke')
    # session() already confirmed the stop. Preview from its final measured pose.
    preview(end,pos)
    if dist(end['q'])>START_TOL:index(connect,pos,base.with_suffix('.after.json'))

def main():
    if sys.argv[1:]!=['4'] or not sys.stdin.isatty():raise RuntimeError('Ожидается repeat 4 в терминале')
    for sig in [signal.SIGHUP,signal.SIGINT,signal.SIGTERM]:signal.signal(sig,s.interrupt)
    with s.exclusive():
        inspect(s.still())
        pos,r=s.opening()
        start=preview(r,pos)
        width=1000*s.gap(s.poses(feedback(r['q'],pos)))
        if not 0<pos<255 or not 5<width<55:raise RuntimeError('Проверить захват')
        s.precheck(pos,start,Replay(4))
        if dist(r['q'])>START_TOL:print('Сначала рука вернётся в исходную позу.')
        print(f'Захват {width:.1f} мм. Один физический взмах 4 без мяча и возврат.')
        print('Ракетка вне модели коллизий. Проверь фиксацию, ход ракетки и кабелей, отсутствие людей в зоне и доступ к аварийной остановке.')
        t=time.monotonic()
        if input('GO для движения, Enter отменяет > ').strip()!='GO':return
        if time.monotonic()-t>60:raise RuntimeError('Подтверждение устарело')
        inspect(s.still())
        pos2,r2=s.opening()
        if abs(pos2-pos)>2 or dist(r2['q'],r['q'])>START_TOL:raise RuntimeError('Изменилась поза или захват')
        preview(r2,pos2)
        base=D/('repeat-'+uuid.uuid4().hex)
        print('Журнал',base)
        cycle(s.connect,pos2,r2,base,True)
if __name__=='__main__':main()
