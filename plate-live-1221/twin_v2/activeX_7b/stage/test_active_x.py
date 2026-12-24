import real as r,engine,numpy as np,json
from contextlib import closing
from pathlib import Path
class Source:
 shift=r.SHIFT
 def reset(self):self.i=0;self.epoch=0.
 def read(self,t):
  while self.i<len(rows) and rows[self.i,0]<=t:
   z=rows[self.i];self.i+=1
   yield z[0],z[1:4],z[4:].reshape(3,5)
def check(q,m):
 u=r.compensated_pose(q,m)
 def pose(x):
  T=r.tool(x)
  return T[:3,3]+T[:3,:3]@m[0],T[:3,:3]@m[1]
 a,R=pose(q);b,S=pose(u)
 v=np.rad2deg(r.Rotation.from_matrix(S@R.T).as_rotvec())
 assert np.allclose(v,[0,.4,0],atol=.001) and np.linalg.norm(a-b)<.00001
 return u,np.linalg.norm(a-b)*1000,max(abs(np.degrees(u-q)))
out=[]
for z in json.load(open('twin_v2/grip49/poses.json')).values():
 out.append(check(np.array(z['q']),(np.array(z['off']),np.array(z['B'])))[1:])
print(len(out),np.max(out,axis=0))
for d in sorted(Path("logs").glob("real-179795*")):
 if not (d/"summary.json").exists() or not json.load(open(d/"summary.json"))["decisions"]:continue
 z=np.load(d/'mount.npz');m=r.attach(**dict(z));q=np.load(d/'rally.npz')['neutral']
 u,err,delta=check(q,m)
 rows=np.fromfile(d/'detections.bin').reshape(-1,19);rows[:,:4]-=float((d/'epoch.txt').read_text())
 deg=[.5,.8,1.2,0.][len(out)%4];out.append(deg);delta=r.compensated_pose(q,m,deg)-q if deg else np.zeros(6)
 with closing(engine.Rally(Source(),q,m,serve_q=u,delta_q=delta)) as a:
  x=r.feedback(z['q'],int(np.argmin(abs(np.array(r.GAPS)-.0383))))
  a.reset(x)
  for i in range(9000):
   a.t=i*.008
   a.drive(x,a.controller.v[:6],(),deadline=None,publish=lambda *args,**kwargs:True)
   x=a.controller.x.copy()
   if a.ready and not a.calls:assert np.allclose(a.goal,u)
   if a.calls:assert np.allclose(a.goal,q+a.player.prev+delta)
   if a.reason or a.calls>=40:break
  print(d,err,delta,a.calls,a.reason)
  assert a.calls==40
