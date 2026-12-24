from pathlib import Path
import numpy as np, sys, tempfile, time
sys.path[:0]=['vision49_j2_rt','vision49_j2']
import engine
import real
from plate import SHIFT,attach
from rally_stream import Recorder,pack
class Feed:
 shift=SHIFT
 def reset(self):self.i=0;self.epoch=ep
 def read(self,t):
  k=self.i
  while self.i<len(b) and b[self.i,0]<=t:self.i+=1
  for u in b[k:self.i].copy():
   yield u[0],u[1:4],u[4:].reshape(3,5)
name='1798119996328599937'
d=Path('logs')/('real-'+name)
ep=float((d/'epoch.txt').read_text());b=np.fromfile(d/'detections.bin').reshape(-1,19)
a=np.load(d/'rally.npz');s=a['steps'];q=a['neutral'];mount=attach(**dict(np.load(d/'mount.npz')))
pos=int(np.argmin(abs(np.array(real.GAPS)-.0391)))
fb=a['feedback']
loads=np.column_stack([a[k] for k in engine.executor.load_arrays([])])
def session(connect,pos,control,report,observe,planner):
 planner.reset(real.feedback(s[0,3:9],pos))
 i=0
 # Reproduce the reference benchmark's final tick after the last logged command.
 extra=np.r_[round((s[-1,0]+.008)*500)*.002,0,0,fb[-1,1:13],np.zeros(12)]
 for u in np.vstack([s,extra]):
  while i<len(fb) and i<=round(u[0]*500):
   v=fb[i]
   observe(dict(t=v[0],q=v[1:7],v=v[7:13],speed=v[13],running=v[14],loads=loads[i]))
   i+=1
  control(None,u[0])
  planner.drive(real.feedback(u[3:9],pos),u[9:15],(),deadline=time.monotonic()+.008,publish=lambda *args,**kw:True)
  if planner.reason:break
 raise KeyboardInterrupt
engine.executor.session=session
with tempfile.TemporaryDirectory(dir="offline") as tmp:
 path=Path(tmp)
 try:engine.rally(None,pos,Feed(),q,mount,path,serve_q=a['serve_q'],delta_q=a['active_delta_q'])
 except KeyboardInterrupt:pass
 result=np.load(path/'rally.npz')
 ref=np.load('vision49_j2_rt/bench349/pace_fixed'+name+'.npz')
 for k,r in [('steps','steps'),('points','points'),('forecasts','fc')]:
  print(k,result[k].shape,ref[r].shape,np.array_equal(result[k],ref[r]))
  assert np.array_equal(result[k],ref[r])
 assert np.array_equal(result['feedback'],fb[:len(result['feedback'])])
with tempfile.TemporaryDirectory(dir="offline") as tmp:
 path=Path(tmp)
 rec=Recorder(path,engine.executor.load_arrays,neutral=q)
 for i in range(5001):
  rec.add('feedback',fb[i]);rec.add('loads',loads[i])
 rec.jobs.put(None);rec.thread.join()
 with (rec.root/'feedback').open('ab') as f:f.write(b'partial tail')
 pack(path)
 z=np.load(path/'rally.npz')
 assert np.array_equal(z['feedback'],fb[:5000]) and np.array_equal(z['moment_seq'],loads[:5000,-1])
 print('recovery ok')

