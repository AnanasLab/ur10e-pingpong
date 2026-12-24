import real,engine,numpy as np,json
from plate import SHIFT,FACE
from contextlib import closing
ex=engine.executor
print(engine.__file__,ex.runtime.LOOKAHEAD_S,ex.runtime.PROGRAM.count(b'lookahead_time=0.09'),FACE+SHIFT)
assert ex.runtime.PROGRAM==ex.stock.PROGRAM.replace(b'lookahead_time=0.035',b'lookahead_time=0.09').replace(b'0.3)',b'0.4)') or ex.runtime.PROGRAM.count(b'lookahead_time=0.09')==6
class Offline:
 shift=SHIFT
 def reset(self):self.epoch=0.;self.i=0
 def read(self,t):
  while self.i<len(rows):
   r=rows[self.i]
   if r[0]+r[4]>t:break
   self.i+=1
   yield r[0]+r[4],r[0]+np.array(engine.CAL['lag_seconds']),r[5:20].reshape(3,5)
for name in ['s_X_+0','s_X_-4','s_Y_+6']:
 p=json.load(open('twin_v2/grip49/poses.json'))[name]
 q=np.array(p['q']);x=real.ctrl.target(q,real.WIDTH)
 rows=np.load('twin_v2/vision49/'+name+'.npz')['vision'][1:]
 with closing(engine.Rally(Offline(),q,(np.array(p['off']),np.array(p['B'])))) as a:
  expected=dict(np.load('vision49_j2/final.npz'))
  assert a.weights.keys()==expected.keys() and all(np.array_equal(a.weights[k],expected[k]) for k in expected)
  a.reset(x)
  assert type(a.filter).__module__=="adapt"
  for i in range(500):
   a.t=i*.008
   a.drive(x,a.controller.v[:6],(),deadline=None,publish=lambda *args,**kwargs:True)
   x=np.r_[a.controller.x[:6],x[6]]
   if a.reason or a.calls>=30:break
  print(name,a.calls,a.reason,a.limited);assert a.calls==30
