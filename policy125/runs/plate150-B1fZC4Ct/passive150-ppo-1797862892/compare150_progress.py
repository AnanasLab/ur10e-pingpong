from pathlib import Path
import numpy as np, json,io,sys
from multiprocessing import Pool
d=Path(sys.argv[1])
d.mkdir()
script=Path('roll150.py').read_text()
script=script.replace('X=[];A=[];', 'extras=[];X=[];A=[];').replace("controlled+=1","controlled+=1;extras.append([float(d[8]),float(b.ball.qvel[2])])").replace("row=dict(seed=seed","row=dict(at_hits=extras,seed=seed")
exec(compile(script.split("if __name__")[0],"roll150.py","exec"))
def checkpoint():
    x=[json.loads(line) for line in Path('metrics.jsonl').read_text().splitlines() if line.endswith('}')]
    return [r['update'] for r in x if r['phase']=='train'][-1]
def read(name):
    data=Path(name+'.npz').read_bytes()
    (d/(name+'.npz')).write_bytes(data)
    with np.load(io.BytesIO(data)) as z:return [z[k] for k in z.files]
params=[read('initial')]
u=checkpoint()
params.append(read('last'))
print(u,checkpoint(),flush=True)
(d/'update').write_text(str(u))
def trial(i):
    return [rollout((i,p,0.,365,True))[-1] for p in params]
with Pool(7) as pool, (d/'paired.jsonl').open('w') as f:
    for rows in pool.imap(trial,range(90560,90560+int(sys.argv[2]))):print(json.dumps(rows,default=float),file=f,flush=True)
