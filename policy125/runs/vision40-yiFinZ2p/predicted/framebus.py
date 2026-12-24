"""One local mapped ring slot for each active simulation. No external communications."""
import os,time,numpy as np
from pathlib import Path
def create(n):
    r=Path('rgb-tmp');r.mkdir(exist_ok=True)
    paths=[('tick','int64',(n,)),('reply','int64',(n,)),('pose','float64',(n,26)),('pic','uint8',(n,3,320,320,3))]
    writer=not os.getenv('WORKER')
    z=[np.memmap(r/name,dtype=dt,shape=shape,mode='w+' if writer else 'r+') for name,dt,shape in paths]
    if writer:
        z[0][:]=0;z[1][:]=0
        (r/'ready').write_text(str(n))
    return z
def wait_ready():
    for _ in range(900):
        f=Path('rgb-tmp/ready')
        if f.exists() and f.stat().st_size>0:return int(f.read_text())
        time.sleep(.10)
    raise TimeoutError('simulation did not start')
