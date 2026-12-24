"""CPU ablation on fixed episodes. Extra latency means a late, unconditional history flush."""
import numpy as np, torch, json
from pathlib import Path
import check_control as cc
@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    f=Path('eval')
    a=dict(np.load(f/'all.npz'))
    test=a['part']=='test';ids=a['ids'][test];guess=a['selected'][test]
    expected=json.loads((f/'control.json').read_text())['test']
    assert expected['ids']==ids.tolist()
    source=f/'matched.npz'
    if not source.exists():
        with np.load('traj.npz') as z:
            np.savez_compressed(source,**{k:(z[k][ids,:1] if k=='state' else z[k][ids]) for k in ['state','acc','params','grip']})
    D=dict(np.load(source))
    model=cc.build('cpu')
    scores={'ids':ids.tolist()}
    for ms in (0,None,16,32,64,96):
        key=str(ms) if ms is not None else 'absent'
        queue=[]; checks=[]
        def reset_event(self,done,hit):
            checks.append(1)
            if ms is None:return done
            queue.append(hit.clone())
            return done if len(queue)<=ms//16 else done|queue.pop(0)
        cc.fast.Fast.reset_event=reset_event
        result=cc.run(np.arange(len(ids)),guess,model,'cpu',D)
        assert len(checks)>0
        if ms==0:assert result['counts']==expected['learned']['counts']
        scores[key]=result
        print(key,result['ge10'],result['stable'],flush=True)
        (f/'impact.json').write_text(json.dumps(scores,indent=2))
if __name__=='__main__':run()
