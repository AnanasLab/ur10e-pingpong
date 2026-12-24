from native import execute,simulate
from partial_motion import *
from metrics import measure
from pathlib import Path
import numpy as np,sys,json
io,dest=map(Path,sys.argv[1:])
guard=controller()
conn=simulate(io)
base=np.load('ur09/108.npy')[0,1:7]
for ms in [108,120]:
 v=get_v(base,ms/1000)
 moves=plan(v,ms/1000)
 for m in moves:m.to+=base-Q
 print('preflight',preflight(base,moves,3,guard,.4))
 rows=execute(conn,3,base,moves,.4,dest/('%d.npy'%ms),guard)
 m=measure(rows);m["end_rad"]=np.max(abs(rows[-1,1:7]-base))
 print(ms,m)
 (dest/('%d.json'%ms)).write_text(json.dumps(m,indent=2))
 q=rows[:,1:7];v=rows[:,7:13]
 print(audit(q,v,np.diff(v,axis=0,prepend=v[:1])/.002,3,guard,.4))
