from pathlib import Path
import torch as t
import stroke, json
import numpy as np
from arm import Arm
from fast import Fast
stroke.configure(3,True)
t.set_num_threads(1)
def check(files):
    logs=[json.loads(f.read_text()) for f in files]
    arm=Arm(len(logs),'cpu')
    arm.q.copy_(t.tensor(np.stack([l['log'][0]['q'] for l in logs])))
    arm.planq.copy_(arm.q)
    arm.queue.copy_(arm.q[:,None])
    F=ref=arm.fk(arm.q)
    zero=t.zeros(len(logs),1)
    errors=[]
    for group in zip(*(l['log'] for l in logs)):
        if any(r['command'] is None for r in group) and errors:break
        if all(r['command'] is None for r in group):continue
        target=t.tensor([r['command'] for r in group])
        F,ref=arm.advance(F,ref,target,zero,zero)
        errors.append(arm.planq-t.tensor([r['goal'] for r in group]))
    print('max mrad',t.stack(errors).abs().amax((0,2))*1000)
if __name__=='__main__':
    paths=[f for f in Path('../raw').glob('*.json') if f.name.count('.')==1]
    for path in paths:check([path])
    a=Fast(4,'cpu')
    for _ in range(160):a.step(t.zeros(4,6))
    print(a.tick)
