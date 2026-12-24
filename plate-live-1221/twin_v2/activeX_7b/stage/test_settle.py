import real,settle_vision49 as s
import numpy as np,json
from unittest.mock import patch
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from pathlib import Path
a=np.load('logs/real-1797947111805380484/coarse/rally.npz')['feedback']
class Replay:
 def __init__(self,mode):self.i=0;self.mode=mode
 def read(self):
  self.i+=1
  return dict(controller_s=self.i*.002,received_s=s.monotonic(),v=a[-1,7:13] if self.i<=100 or self.mode=='busy' else np.zeros(6),normal=self.mode!='fault',running=self.mode=='running',safety_bits=1,offset=s.stand.OFFSET)
for mode in ('settle','fault','running','busy'):
 f=Replay(mode)
 with TemporaryDirectory() as d,patch.object(s.stand,'rtde',return_value=nullcontext(f)),patch.object(s,'monotonic',side_effect=lambda:f.i*.002),patch.object(s.stand.idle.__globals__['time'],'monotonic',side_effect=lambda:f.i*.002):
  try:s.wait_idle(Path(d))
  except RuntimeError:
   if mode=='settle':raise
  else:assert mode=='settle' and f.i==200
  print(mode,json.loads((Path(d)/'handover.json').read_text()))
