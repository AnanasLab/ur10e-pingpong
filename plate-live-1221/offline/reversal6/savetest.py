from contextlib import ExitStack
from backends.stand.jog import stand
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,'vision49_live')
import engine
ex=engine.executor
assert ex.runtime.PROGRAM.replace(ex.LOGGER,b'') == ex.stock.PROGRAM.replace(b'lookahead_time=0.035',b'lookahead_time=0.08').replace(b'0.3:',b'0.4:')
with ExitStack() as st:
 link=ex.LoadLink(st,stand.connect,read_only=True)
 data=[link.sample() for _ in range(1001)]
print(len(data),np.diff([r['t'] for r in data]).max(),data[-1]['loads'][24:30])
from types import SimpleNamespace as NS
class Fake:
 def __init__(self,*a,**kw):
  self.filter=NS(recovered=[(8,10.904,2)])
  self.track=NS(outliers=0)
  self.side=NS(size=0,wall=0,corner=0,jumps=0,isolated=0)
  self.player=NS(flight=0)
  self.reason='test'
  self.log=self.points=self.forecasts=[]
  self.serve_q=self.delta_q=np.zeros(6)
  self.calls=0
  self.control=None
 def close(self):pass
def replay(*args,observe,**kw):
 for row in data: observe(row)
 return data[-1]
engine.Rally=Fake
ex.session=replay
path=Path('loads.JYbfI6/check')
path.mkdir(exist_ok=True)
engine.rally(None,None,None,np.zeros(6),None,path)
with np.load(path/'rally.npz') as z:
 assert z["recovered_turns"].tolist()==[[8,10.904,2]]
 assert z['feedback'].shape==(1001,15)
 assert np.array_equal(z['feedback'][:,0],[r['t'] for r in data])
 fields=['actual_current_A','joint_temperature_C','target_moment_Nm','target_current_A','target_qdd_rad_s2','compensated_moment_Nm','moment_seq']
 assert np.array_equal(np.column_stack([z[k] for k in fields]),[r['loads'] for r in data])
 print(fields)
