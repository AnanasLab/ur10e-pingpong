from projection import CAMS
from sorbonne.model import cameras
from pathlib import Path
from dataset import *
from align import estimate
from level import predict
s=Sight()
try:
 with open(str(Path(__file__).with_name('mounts150.jsonl')),'w') as f:
    for i in range(1,289):
        c=episode(i);b=Bench(c);rgb=RGB(c,s)
        try:
            if not b.grip():continue
            im=rgb.at(0,lambda t:(b.racket.qpos[:3],b.R,FACE+[0,0,1.9],b.q))
            CAMS[0]['T']=cameras(ctrl.poses(ctrl.target(b.q,WIDTH)))['wrist'].tolist()
            a=estimate([rgb.colour(x,j) for j,x in enumerate(im)])
            if a is None:continue
            q=predict(*a[:2])
            print(json.dumps(dict(seed=i,deg=c['deg'],offset_mm=c['offset_mm'],goal=q.tolist(),residual=a[3])),file=f,flush=True)
        finally:b.close()
finally:s.close()
