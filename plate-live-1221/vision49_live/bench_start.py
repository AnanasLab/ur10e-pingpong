import real,time,tempfile
from pathlib import Path
with real.stand.exclusive(),tempfile.TemporaryDirectory(dir='offline') as d:
 p=Path(d).resolve().relative_to(Path.cwd());start=time.time()
 with real.cameras(p) as src:
  print('seconds',time.time()-start,'ready/live',[(p/k).stat().st_mtime-start for k in ('ready','live')],flush=True)
