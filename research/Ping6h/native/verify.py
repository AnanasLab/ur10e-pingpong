"""Paired runs using PingLimits native task and the selected six-hour policy."""
from pathlib import Path
import os, sys, json
root=Path(__file__).resolve().parents[1]
base=root.parent/'PingLimits'
sys.path[:0]=[str(base),str(base/'common')]
from probe import select,one,Night,np,ctrl
os.environ['PING_LOFT']='1'
m=dict(np.load(root/'remote/run/best.npz'))
part=int(sys.argv[1])
bkp=ctrl.ACC.copy()
s=Night(0,'')
try:
    with (root/'native'/f'check{part}.jsonl').open('w') as f:
        for seed in range(200001+part,200025,4):
            for mode in ['half','wide']:
                select(mode)
                for contact in ['random','d65']:
                    r=one(s,seed,contact,mode,m,None)
                    print(json.dumps(r),file=f,flush=True)
finally:
    ctrl.ACC[:]=bkp
    s.ref.close()
    s.task.close()
