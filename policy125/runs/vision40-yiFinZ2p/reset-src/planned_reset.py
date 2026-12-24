"""Same 400 held-out cases, no contact events given to tracker."""
import json
import torch
from pathlib import Path
import numpy as np
import check_control as cc
@torch.inference_mode()
def test():
    torch.set_num_threads(2)
    f=Path('eval')
    a=dict(np.load(f/'all.npz'))
    test=a['part']=='test';ids=a['ids'][test];guess=a['selected'][test]
    expected=json.loads((f/'control.json').read_text())['test']
    assert expected['ids']==ids.tolist()
    D=dict(np.load(f/'matched.npz'))
    model=cc.build('cpu')
    scores={'ids':ids.tolist()}
    for use_plan in [False,True]:
        cc.fast.Fast.use_planned_reset=use_plan
        key='planned' if use_plan else 'perfect'
        result=cc.run(np.arange(len(ids)),guess,model,'cpu',D)
        if not use_plan: assert result['counts']==expected['learned']['counts']
        scores[key]=result
        print(key,result['ge10'],result['stable'],flush=True)
    (f/'planned.json').write_text(json.dumps(scores,indent=2))
if __name__=='__main__':test()
