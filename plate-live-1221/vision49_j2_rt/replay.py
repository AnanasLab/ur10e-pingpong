import sys
sys.path.insert(1,'vision49_j2')
import real,engine,numpy as np,json,time,gc
from plate import attach,SHIFT
from pathlib import Path
from contextlib import closing
class Offline:
 shift=SHIFT
 def reset(self):self.epoch=ep;self.i=0
 def read(self,t):
  while self.i<len(b) and b[self.i,0]<=t:
   u=b[self.i];self.i+=1
   yield u[0],u[1:4],u[4:].reshape(3,5)
for name in ['1798118093625869651','1798118710116006635']:
 d=Path('logs')/('real-'+name)
 ep=float((d/'epoch.txt').read_text())
 b=np.fromfile(d/'detections.bin').reshape(-1,19)
 a=np.load(d/'rally.npz')
 s=a['steps'];fc=a['forecasts'];q=a['neutral'];mount=attach(**dict(np.load(d/'mount.npz')))
 pos=int(np.argmin(abs(np.array(real.GAPS)-.0391)))
 armed=s[np.flatnonzero(s[:,1]>0)[0],0]-fc[0,0]
 with closing(engine.Rally(Offline(),q,mount,serve_q=a['serve_q'],delta_q=a['active_delta_q'])) as r:
  gc.collect();gc.disable()
  r.reset(real.feedback(s[0,3:9],pos))
  times=[]
  for row in s:
   x=real.feedback(row[3:9],pos)
   r.t=row[0]
   start=time.perf_counter()
   r.drive(x,row[9:15],(),deadline=start+.008,publish=lambda *a,**kw:True)
   times.append(1e3*(time.perf_counter()-start))
   if r.reason:break
  gc.enable()
  print(name,engine.__file__,pos,len(s),len(times),r.reason,r.armed,armed,r.calls,len(fc),np.percentile(times,[50,95,99,99.9,100]),sum(np.array(times)>6))
  print('command max',np.max(abs(np.array(r.log)[:,15:21]-s[:len(times),15:21])))
  np.savez(Path('vision49_j2_rt')/(sys.argv[1]+name+'.npz'),goal=np.array(r.log),times=times,fc=r.forecasts)
