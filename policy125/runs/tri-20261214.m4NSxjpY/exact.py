"""Timestamped camera and command transport around Sorbonne Lab, independent of the policy."""
import argparse,time
import numpy as np
from pathlib import Path
from bench import Task,wrap,trial,select
from sensor import render_on,wrist,cv
from wristlift import Loft
from entry import make_controller
from sorbonne_control.environment import due,gap
from channel import Channel,jitter

class SubstepDriver:
    # Each Env.step spans [8j,8j+8] ms. Camera exposure at 8j+4, policy at
    # 8j+2, joint target applied at 8j. Delay laws are independent of these clocks.
    def __init__(self,task):
        self.task=task;self.env=e=task.e
        assert e.command_delay==0 and e.policy_hz==125 and e.camera_hz==60
        e.capture_enabled=False
        backend=task.backend
        self.original=backend.advance
        backend.advance=self.advance
        self.active=False
    def begin(self,part,save,camera,command,legacy=False,batch=False):
        self.active=True;self.player=part;self.player.reset()
        self.frames=Channel(camera);self.commands=Channel(command)
        self.save=save;self.legacy=legacy;self.batch=batch
        self.exp=1;self.cost=[];self.audit=[];self.camlog=[];self.sent=[]
        self.tick=-1;self.poses=[]
    def advance(self,n,frames):
        state=self.original(n,frames)
        if not self.active:return state
        c=self.env.controller
        ms=round(state['solver_time']*1000)
        assert abs(state['solver_time']-ms/1000)<1.e-7 and n==1
        assert ms-8*self.tick in [2,4,6,8]
        if ms%8==2:
            packet=None if self.batch else self.frames.sample(ms)
            if packet is None:stamp,q_image,image=-1,None,None
            else:stamp,(q_image,image)=packet
            q=c.x[:6]-.006*c.v[:6]
            obs=dict(q=q.copy(),dq=c.v[:6].copy(),time=ms*.001,image=image,q_image=q_image,
                     image_timestamp=stamp*.001 if stamp>=0 else None,
                     motion_blocked=c.blocked,gripper_width=gap(c.frames))
            if self.batch:obs["frames"]=[(s*.001,q0,img) for s,(q0,img) in self.frames.drain(ms)]
            if hasattr(self,'side_lines'):obs['sides']=[(k,s,img) for k,line in self.side_lines.items() for s,img in line.drain(ms)]
            if self.legacy:obs['image_age']=(ms-stamp)*.001 if stamp>=0 else None
            start=time.perf_counter()
            u,g=self.player.policy(obs)
            self.cost.append((time.perf_counter()-start)*1000)
            if self.batch:stamp=round(self.player.last*1000) if self.player.last>=0 else -1
            self.commands.put(ms,(stamp,u.copy(),g));self.sent.append([ms,stamp,*u])
            self.poses.append([ms,*q,*c.v[:6]])
        if ms%8==4 and self.tick==due(self.exp,60)-1:
            self.exp+=1
            q=(c.x[:6]-.004*c.v[:6]).copy()
            links=c.frames if frames is None else {k:x[0] for k,x in frames.items()}
            images=self.env.scene.capture(links,state['objects'])
            rgb=images['wrist']
            if hasattr(self,'side_lines'):self.sides_capture(images,ms,self.exp-2)
            self.frames.put(ms,(q,rgb))
            self.camlog.append([ms,*q])
            if self.save is not None:
                cv.imwrite(str(self.save/f'{ms:05}.webp'),wrist(rgb)[:,:,::-1],[cv.IMWRITE_WEBP_QUALITY,87])
        return state
    def policy(self,o):
        self.tick+=1;ms=round(o['time']*1000);assert ms==8*self.tick
        packet=self.commands.sample(ms)
        if packet is None:sent,stamp,u,g=-1,-1,o['q'],.0285
        else:sent,(stamp,u,g)=packet
        self.audit.append([ms,sent,stamp,*u])
        return u,g
    def reset(self):pass
    def __getattr__(self,k):return getattr(self.player,k)
    def finish(self,res):
        self.active=False
        res.update(consumed=np.asarray(getattr(self.player,'used',[])),applied=np.asarray(self.audit),issued=np.asarray(self.sent),
                   exposures=np.asarray(self.camlog),telemetry=np.asarray(self.poses),
                   cam_arrival=np.asarray(self.frames.history),cmd_arrival=np.asarray(self.commands.history),
                   cost_ms=np.asarray(self.cost),forecast_q=np.array(getattr(self.player,'path',[])))
        return res

def exact_group(tag,mat,mode,first,count,save,number,cam,cmd,estimate,cam_jitter,cmd_jitter,local,rest,batch):
    rows=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    select('high');root=Path(tag);root.mkdir(exist_ok=True)
    with Task(False,width=.0285,d=mat) as task:
        wrap(task)
        if local:
            from local_view import render_local
            render_local(task)
        else:render_on(task,('wrist',))
        timer=SubstepDriver(task)
        for j in range(first,first+count):
            path=root/f'{j}.npz'
            folder=root/str(j) if save and j==first else None
            if folder:folder.mkdir(exist_ok=True)
            player=make_controller(estimate/1000) if mode=='new' else Loft()
            timer.begin(player,folder,jitter(cam,cam_jitter,2*j),jitter(cmd,cmd_jitter,2*j+1),mode=='old',batch)
            row=rows[j].copy()
            if rest:
                row[6]=.020;row[7:13]=0
            r=timer.finish(trial(task,row,timer,number,'rgb',delay=0))
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**r,settings=[mat,cam,cmd,estimate,cam_jitter,cmd_jitter],
                            trial_id=j,mode=mode,local=local,rest=rest,batch=batch)
            tmp.replace(path)
            print(tag,j,r['stop'],len(r['events']),np.round(r['h']*100).astype(int),'off',round(r['offset'].max(initial=0)*1e3),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--mode',default='new',choices=['old','new'])
    for arg,val in [('mat',25),('first',1152),('count',24),('number',20)]:
        p.add_argument('--'+arg,type=int,default=val)
    for arg,val in [('cam',70),('cmd',70),('estimate',70),('cam-jitter',0),('cmd-jitter',0)]:
        p.add_argument('--'+arg,type=float,default=val)
    for arg in ['save','local','rest','batch']:p.add_argument('--'+arg,action='store_true')
    exact_group(**vars(p.parse_args()))
