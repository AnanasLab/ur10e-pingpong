import real as r
from pathlib import Path
import numpy as np, cv2 as cv,time,tempfile
from unittest.mock import patch
from contextlib import closing
for d in sorted(Path('logs').glob('real-17979473*')):
 q=np.load(d/'mount.npz')['q']
 imgs=[cv.imread(str(d/f'grip{i}.png'))[:,:,::-1] for i in range(3)]
 class Source:
  maps=None
  shift=r.SHIFT
 with tempfile.TemporaryDirectory() as td,patch.object(r,'sample',lambda _:(np.full(3,time.monotonic()),imgs)):
  goal,mount=r.locate(Source(),q,Path(td),aligned=True)
  T=r.tool(goal)
  with closing(r.Rally(Source(),goal,mount)) as run:
   run.preview(r.feedback(q,int(np.argmin(abs(np.array(r.GAPS)-.0383)))))
   print(d.name,'goal nominal residual mm,deg',np.round((T[:3,3]+T[:3,:3]@mount[0]-r.FACE-r.SHIFT)*1000,2),round(r.tilt(T[:3,:3]@mount[1]),3))
