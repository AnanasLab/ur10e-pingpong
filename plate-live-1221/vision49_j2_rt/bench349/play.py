import os,sys,time,socket,gc,resource
from pathlib import Path
import numpy as np
from contextlib import closing
sys.path[0:0]=['vision49_j2_rt','vision49_j2']
import types
engine=types.ModuleType('engine')
engine.__file__=str(Path('vision49_j2_rt/engine.py').resolve())
exec(compile((Path(__file__).parent/(sys.argv[1]+'.py')).read_text(),engine.__file__,'exec'),engine.__dict__)
sys.modules['engine']=engine
import real
from plate import SHIFT,attach
from collections import deque
from time import monotonic as now
root=Path(__file__).parent
old=sys.argv[1]=='old'
if old:
 import inspect
 txt=inspect.getsource(engine.Rally)
 txt=txt.replace('if self.ready and not self.home_only:\n            self.vision','if self.ready and not self.home_only and self.t>=self.next-1.e-6:\n            self.vision')
 exec(txt,engine.__dict__)
class Feed:
 shift=SHIFT
 def reset(self):self.i=0;self.epoch=ep
 def read(self,t):
  k=self.i
  while self.i<len(b) and b[self.i,0]<=t:self.i+=1
  for u in b[k:self.i].copy():
   yield u[0],u[1:4],u[4:].reshape(3,5)
def publish(q,deadline):
 global slack
 slack=deadline-now()
 return True
for name in ['1798119996328599937']:
 d=Path('logs')/('real-'+name)
 ep=float((d/'epoch.txt').read_text());b=np.fromfile(d/'detections.bin').reshape(-1,19)
 a=np.load(d/'rally.npz');s=a['steps'];fc=a['forecasts'];q=a['neutral'];mount=attach(**dict(np.load(d/'mount.npz')))
 pos=int(np.argmin(abs(np.array(real.GAPS)-.0391)))
 feed=Feed()
 with closing(engine.Rally(feed,q,mount,serve_q=a['serve_q'],delta_q=a['active_delta_q'])) as r:
  gc.collect();gc.disable();r.reset(real.feedback(s[0,3:9],pos))
  tt=round((s[-1,0]+.008)*500)
  rows={round(u[0]*500):u for u in s}
  rows[tt]=np.r_[tt*.002,0,0,a['feedback'][-1,1:13]]
  rx,tx=socket.socketpair(socket.AF_UNIX,socket.SOCK_DGRAM)
  t0=now()+.2
  pid=os.fork()
  if pid==0:
   rx.close()
   for k in range(tt+1):
    at=t0+k*.002;dt=at-now()
    if dt>0:time.sleep(dt)
    tx.send(bytes(600))
   os._exit(0)
  tx.close();feed.i=0
  events=[]
  for k in range(tt+1):
   rx.recv(1024);deadline=now()+.008
   if k not in rows:continue
   row=rows[k];x=real.feedback(row[3:9],pos);r.t=row[0];i=feed.i
   ru=resource.getrusage(resource.RUSAGE_SELF)
   r.drive(x,row[9:15],(),deadline=deadline,publish=publish)
   post=resource.getrusage(resource.RUSAGE_SELF)
   event=[row[0],(deadline-.008-t0-k*.002)*1000,(.008-slack)*1000,*[v*1000 for v in r.timings[-1][2:7]],feed.i-i,post.ru_nivcsw-ru.ru_nivcsw,post.ru_minflt-ru.ru_minflt]
   events.append(event)
   if slack<0 or k==tt:print(name,sys.argv[1],np.round(event,3),flush=True)
   if len(events)%2500==0:
    print('progress',k,tt,len(r.track.history),np.percentile(np.array(events)[:,2],[99,99.9,100]),flush=True)
   if r.reason:break
  rx.close();os.waitpid(pid,0);gc.enable()
  np.savez(root/('pace_'+sys.argv[1]+name+'.npz'),events=events,fc=r.forecasts,steps=r.log,points=r.points)
