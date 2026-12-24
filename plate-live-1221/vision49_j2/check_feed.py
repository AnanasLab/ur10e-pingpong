from pathlib import Path
import tempfile,time,subprocess
import numpy as np
from camera import Feed,SIZES
with tempfile.TemporaryDirectory(dir="vision49_j2") as tmp:
 path=Path(tmp).relative_to(Path.cwd())
 frames=np.memmap(path/'frames','uint8','w+',shape=(3,8,320,320,3))
 stamps=np.memmap(path/'stamps','float64','w+',shape=(3,8))
 gate=np.memmap(path/'record_from','float64','w+',shape=(1,))
 gate[0]=0
 with subprocess.Popen(['bash','rgb_sim','vision49_j2/camera.py',str(path)]) as job:
  try:
   start=time.monotonic()
   while not (path/'ready').exists():
    if job.poll()!=None or time.monotonic()-start>60:raise RuntimeError('startup')
    time.sleep(.02)
   f=Feed(path)
   f.reset()
   (path/'live').touch()
   for i in range(25):
    stamps[:,i%8]=time.monotonic()
    time.sleep(1/60)
   rows=list(f.read(time.monotonic()))
   print('packets',len(rows),'shape',rows[-1][-1].shape)
   assert len(rows)>10 and all(det.shape==(3,5) and np.isfinite(det).all() for _,_,det in rows)
  finally:
   (path/'finished').touch()
  assert job.wait(timeout=20)==0
