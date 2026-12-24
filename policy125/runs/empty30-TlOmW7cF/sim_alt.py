"""Finite samples in an isolated URSim, no hardware endpoint."""
from native import execute,simulate
from geometry import Q
from motion import Move,HALF,controller
from metrics import measure
from pathlib import Path
import numpy as np,sys,json
io,dest=map(Path,sys.argv[1:])
guard=controller()
conn=simulate(io)
for ms in [108,120]:
 d=np.load('branch5-%d.npz'%ms)
 start=d['q'][0]
 v=(d['q'].max(0)-d['q'].min(0))/(HALF-ms/1000)
 low=d['q'][np.argmin(d['q'][:,3])];high=d['q'][np.argmax(d['q'][:,3])]
 assert np.max(abs(low+high-2*start))<1e-8
 moves=[Move(high,.65,.1)]+[Move(low if i%2==0 else high,2.,max(v)) for i in range(7)]+[Move(start,.65,.1)]
 rows=execute(conn,3,start,moves,.3,dest/('%d.npy'%ms),guard)
 m=measure(rows);m["end_rad"]=np.max(abs(rows[-1,1:7]-start))
 print(ms,m)
 (dest/('%d.json'%ms)).write_text(json.dumps(m,indent=2))
 import subprocess
 subprocess.run([sys.executable,"actual_winter.py",str(dest)],check=True)
