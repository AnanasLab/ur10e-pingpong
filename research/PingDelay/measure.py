"""Simulation driver. The plant owns its own fixed-length FIFO. Never share it with the participant."""
import argparse
from bench import *
from timed import Anticipate,Loft
from sensor import render_on,wrist,cv
from collections import deque
from sorbonne_control.environment import ticks

class Line:
    def __init__(self,player,delay):
        self.player=player;self.delay=delay
    def __getattr__(self,k):return getattr(self.player,k)
    def reset(self):
        self.player.reset()
        self.fifo=None;self.last=-2;self.audit=[];self.latency=[]
    def policy(self,o):
        now=round(o['time']/DT);stamp=-1
        if self.fifo is None:
            self.fifo=deque([(i,o['q'].copy(),.0285,-1) for i in range(-self.delay,0)])
        if o['image_age'] is not None:
            stamp=round((o['time']-o['image_age'])/DT)
        start=time.perf_counter()
        q,w=self.player.policy(o)
        self.latency.append((time.perf_counter()-start)*1e3)
        self.fifo.append((now,q.copy(),w,stamp))
        src,u,g,used=self.fifo.popleft()
        self.audit.append([now,stamp,src,used,*q,*u])
        return u,g

def play(task,row,player,lag,n=20,save=None):
    line=Line(player,lag);e=task.e
    def save_frame(stamp,q,rgb):
        cv.imwrite(str(save/f'{stamp:04d}.webp'),wrist(rgb['wrist'])[:,:,::-1],[cv.IMWRITE_WEBP_QUALITY,88])
    if save is not None:save.mkdir(exist_ok=True)
    e.on_frame=save_frame if save is not None else None
    assert e.command_delay==0. and e.policy_hz==125 and e.camera_hz==60
    r=trial(task,row,line,n,'rgb',delay=0)
    r['audit']=np.asarray(line.audit);r['cost_ms']=np.asarray(line.latency)
    r['forecast_q']=np.array(getattr(player,'path',[]))
    return r

def group(tag,mat,mode,first,count,delay,cam,model,save,number):
    rows=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    select('high');root=Path(tag);root.mkdir(exist_ok=True)
    start=time.monotonic()
    with Task(False,width=.0285,d=mat) as task:
        wrap(task);render_on(task,('wrist',))
        task.e.lag=cam
        for j in range(first,first+count):
            player=Anticipate(ticks=model,early=True) if mode=='new' else Loft()
            r=play(task,rows[j],player,delay,number,(root/str(j)) if save and j==first else None)
            np.savez_compressed(root/f'{j}.npz',**r,settings=[mat,cam,delay,model],trial_id=j,mode=mode)
            print(tag,j,r['stop'],len(r['events']),np.round(r['h']*100).astype(int),'off',round(r['offset'].max()*1e3),'sec',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--mode',default='new',choices=['old','new'])
    for arg,val in [('mat',25),('first',1152),('count',24),('delay',ticks(.07)),('cam',ticks(.07)),('model',ticks(.07)),('number',20)]:
        p.add_argument('--'+arg,type=int,default=val)
    p.add_argument('--save',action='store_true')
    group(**vars(p.parse_args()))
